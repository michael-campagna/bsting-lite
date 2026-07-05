"""Loader for Zoidberg-generated FCI grid NetCDF files.

Reads only *primitive* quantities -- real-space positions and grid-index
spacings -- not the metric tensor / Jacobian fields Zoidberg also happens to
write (``g11``, ``g_22``, ``J``, ...). Those are recomputed independently in
``grid/geometry.py`` rather than trusted from the file: production grids
referenced by hermes-3 (e.g. W7-X grids) aren't guaranteed to come from the
same generator/accuracy settings as the bundled Zoidberg pipeline, so
bsting_rf owns the metric computation and treats any metric fields already in
the NetCDF as, at most, an optional cross-check.

Variable naming matches ``zoidberg.zoidberg.parallel_slice_field_name``:
offset +/-1 fields are prefixed ``forward_``/``backward_`` (e.g.
``forward_xt_prime``, ``backward_R``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr


@dataclass(frozen=True)
class RawGrid:
    """Primitive quantities read directly from a .fci.grid.nc file."""

    nx: int
    ny: int
    nz: int
    mxg: int  # radial guard cells (Zoidberg's "MXG")
    myg: int  # number of parallel-slice offset levels available ("MYG"/nslice)

    R: np.ndarray  # (nx, ny, nz) real-space major radius at each grid point
    Z: np.ndarray  # (nx, ny, nz) real-space height at each grid point

    dx: np.ndarray  # (nx, ny, nz) grid-index spacing in x
    dy: np.ndarray  # (nx, ny, nz) grid-index spacing in y
    dz: np.ndarray  # (nx, ny, nz) grid-index spacing in z

    # Field-line-following data (precomputed offline by Zoidberg's tracer):
    # fractional (x, z) index of where the field line starting at (x, y, z)
    # lands after one step of +-1 in y.
    forward_xt_prime: np.ndarray
    forward_zt_prime: np.ndarray
    backward_xt_prime: np.ndarray
    backward_zt_prime: np.ndarray

    # Real-space landing position of the same forward/backward trace -- used
    # to (re)compute the parallel metric component in grid/geometry.py.
    forward_R: np.ndarray
    forward_Z: np.ndarray
    backward_R: np.ndarray
    backward_Z: np.ndarray

    ycoords: np.ndarray  # (ny,) toroidal-angle-like y coordinate of each plane

    # Magnetic field magnitude. Unlike the metric/Jacobian, this is a *physical*
    # field-model quantity, not something derivable from grid embedding
    # geometry (R, Z) alone -- recomputing it would mean re-implementing
    # Zoidberg's field evaluation, which the plan deliberately keeps out of
    # scope. Read directly from the file.
    Bxy: np.ndarray


def load_raw_grid(path: str | Path) -> RawGrid:
    with xr.open_dataset(path) as ds:
        nx = int(ds["nx"].values)
        ny = int(ds["ny"].values)
        nz = int(ds["nz"].values)
        mxg = int(ds["MXG"].values) if "MXG" in ds else 2
        myg = int(ds["MYG"].values) if "MYG" in ds else 1

        def field(name: str) -> np.ndarray:
            return np.asarray(ds[name].values)

        # ycoords isn't always stored as its own variable; fall back to the
        # y-cell-centre spacing if that's all the file provides.
        if "ycoords" in ds:
            ycoords = field("ycoords")
        else:
            dy = field("dy")
            ycoords = np.cumsum(dy[0, :, 0]) - dy[0, 0, 0]

        return RawGrid(
            nx=nx,
            ny=ny,
            nz=nz,
            mxg=mxg,
            myg=myg,
            R=field("R"),
            Z=field("Z"),
            dx=field("dx"),
            dy=field("dy"),
            dz=field("dz"),
            forward_xt_prime=field("forward_xt_prime"),
            forward_zt_prime=field("forward_zt_prime"),
            backward_xt_prime=field("backward_xt_prime"),
            backward_zt_prime=field("backward_zt_prime"),
            forward_R=field("forward_R"),
            forward_Z=field("forward_Z"),
            backward_R=field("backward_R"),
            backward_Z=field("backward_Z"),
            ycoords=ycoords,
            Bxy=field("Bxy") if "Bxy" in ds else field("B"),
        )


def load_dagp_fv_fields(path: str | Path) -> dict[str, np.ndarray] | None:
    """The dagp_fv_{XX,XZ,ZX,ZZ,volume} fields Zoidberg's
    stencil_dagp_fv.py precomputes for ``anomalous_diffusion_3d``'s
    perpendicular operator (operators/perpendicular.py::div_a_grad_perp_fv)
    -- an optional cross-check input, not a primitive this project trusts
    by default (see operators/perpendicular.py::resolve_dagp_fv_factors).
    Returns None if the grid file doesn't have them.
    """
    keys = ("XX", "XZ", "ZX", "ZZ", "volume")
    with xr.open_dataset(path) as ds:
        names = {k: f"dagp_fv_{k}" for k in keys}
        if not all(name in ds for name in names.values()):
            return None
        return {k: np.asarray(ds[name].values) for k, name in names.items()}
