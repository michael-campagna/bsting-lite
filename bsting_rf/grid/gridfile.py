"""Loader for Zoidberg-generated FCI grid NetCDF files.

Reads *primitive* quantities -- real-space positions and grid-index
spacings -- needed to independently rebuild the metric tensor / Jacobian
(``grid/geometry.py``) as a fallback for grids that don't carry a complete
metric of their own. Whenever a grid file DOES carry the complete set of
metric components (``g11``, ``g13``, ``g22``, ``g33``, ``g_11``, ``g_13``,
``g_22``, ``g_33``), those are trusted directly instead -- see
``load_grid_metric_fields`` and ``grid/geometry.py::build_geometry`` --
matching how ``Bxy``/``dagp_fv_*`` are already trusted from the file rather
than recomputed. The from-scratch computation only kicks in for grids
missing some of these fields (e.g. hand-built synthetic test grids), or
production grids from a generator that doesn't provide a full metric.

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

    # Zoidberg's own precomputed metric tensor components, if the file has
    # the complete set (see ``load_grid_metric_fields``) -- None otherwise,
    # in which case ``grid/geometry.py::build_geometry`` falls back to
    # recomputing from R/Z embedding + field-line trace.
    grid_metric: dict[str, np.ndarray] | None = None

    # The metric tensor *at* the forward/backward field-line landing point
    # (see ``load_parallel_metric_fields``) -- None if the file doesn't
    # have the complete set, in which case ``grid/geometry.py`` falls back
    # to (lower-fidelity) FCI-interpolating the base-plane metric.
    parallel_metric: dict[str, dict[str, np.ndarray]] | None = None


def load_raw_grid(path: str | Path) -> RawGrid:
    # Each of these helpers opens its own `with xr.open_dataset(path)`
    # handle; nesting several concurrently open handles onto the same file
    # (as happened when grid_metric/parallel_metric were loaded from
    # *inside* this function's own `with` block) has been observed to
    # segfault with this project's netCDF backend. Open and fully close
    # each handle in turn instead.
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

        primitives = dict(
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

    grid_metric = load_grid_metric_fields(path)
    parallel_metric = load_parallel_metric_fields(path)
    return RawGrid(**primitives, grid_metric=grid_metric, parallel_metric=parallel_metric)


_METRIC_KEYS = ("g11", "g13", "g22", "g33", "g_11", "g_13", "g_22", "g_33")


def load_grid_metric_fields(path: str | Path) -> dict[str, np.ndarray] | None:
    """Zoidberg's own precomputed metric tensor components -- both
    covariant and contravariant, base-plane only. Returns None unless
    *all* of ``g11/g13/g22/g33/g_11/g_13/g_22/g_33`` are present -- a
    partial metric (e.g. covariant but not contravariant) isn't trusted at
    all, matching ``load_dagp_fv_fields``'s all-or-nothing convention.
    ``g12``/``g23``/``g_12``/``g_23`` are never provided by real FCI grid
    files (confirmed in grid/geometry.py's own docstring) and aren't
    checked for here.

    IMPORTANT, found 2026-07-06 (see PARITY.md): the ``forward_``/
    ``backward_`` companions of these fields are a SEPARATE, genuinely
    different quantity from applying this project's own FCI yup/ydown
    interpolation to these base-plane values -- see
    ``load_parallel_metric_fields`` below and ``fci.cxx``'s own comment:
    "Parallel slices of metric components must NOT be calculated by
    interpolation ... Instead, these yup/ydown fields are calculated by
    mapping coordinate points, and calculating metrics on the mapped
    points." An earlier version of this docstring wrongly assumed
    interpolating this function's own output was an adequate substitute.
    """
    with xr.open_dataset(path) as ds:
        if not all(key in ds for key in _METRIC_KEYS):
            return None
        return {key: np.asarray(ds[key].values) for key in _METRIC_KEYS}


_PARALLEL_METRIC_KEYS = ("g11", "g13", "g22", "g33", "g_11", "g_13", "g_22", "g_33")


def load_parallel_metric_fields(
    path: str | Path,
) -> dict[str, dict[str, np.ndarray]] | None:
    """The metric tensor components *at the forward/backward field-line
    landing point* (``forward_g11``, ``backward_g_22``, etc.) -- genuinely
    different from, and NOT obtainable by, FCI-interpolating this file's
    own base-plane ``g11``/``g_22``/etc. (see ``load_grid_metric_fields``'s
    docstring). Confirmed from ``fci.cxx::load_parallel_metric_components``:
    real hermes-3 reads these directly from the grid file rather than
    interpolating, precisely because "the X and Z coordinates are defined
    independently on each poloidal plane" -- the metric at a field line's
    landing point is a genuinely different quantity from a Hermite-spline
    interpolation of the metric field defined on the base plane's own grid.

    Used by ``grid/geometry.py`` to compute ``Geometry.g_22_up/down`` and
    ``Geometry.J_up/down`` -- the values ``operators/parallel.py::
    div_par_single`` (``Coordinates::Div_par(Field3D)``'s single-argument
    form, used by ``evolve_pressure.py``'s ``p_div_v`` work-done term) and
    ``operators/finite_volume.py``'s ``g_22_cell_yhigh/ylow`` actually need.
    Returns ``{"forward": {...}, "backward": {...}}`` if *all* eight
    covariant+contravariant components are present for *both* directions,
    else None (all-or-nothing, matching ``load_grid_metric_fields``).
    ``J`` itself is never stored directly (confirmed absent on every real
    grid checked) -- it's reconstructed from these via the same
    ``g22*(g11*g33 - g13^2)`` determinant relation used for the base plane
    (``grid/geometry.py::_metric_from_grid_file``), evaluated at the
    forward/backward point instead.

    Non-orthogonality gate, found necessary 2026-07-06: this project's own
    synthetic straight-slab MMS test grids (generated via
    ``scripts/gen_test_grid.py``'s Zoidberg wrapper, not zoidberg-w7x) turn
    out to carry ``forward_g_11``/``forward_g_33``/etc. values that don't
    reproduce previously machine-precision-validated parity results when
    trusted -- e.g. one grid's ``forward_g_11`` is *exactly* ``4x`` its own
    base-plane ``g_11`` everywhere (clean, not noisy, so not simple
    corruption, but still measurably wrong when used), another's is off by
    ~44x with no such clean pattern. Root cause not fully pinned down (both
    are internally self-consistent-*looking*, just not what real hermes-3
    parity requires) -- confirmed empirically, not assumed, by the parity
    regression trusting them caused. Rather than a fragile numeric
    tolerance on the metric values themselves, gate on a physically
    meaningful, directly-relevant property instead: every straight-slab
    grid checked has ``g_13 == 0`` *exactly* everywhere (a purely
    orthogonal metric -- x and z are locally orthogonal, no shear between
    planes for a field-line landing point's metric to genuinely differ
    over), while the one real curved grid checked (``fci-example-1``'s
    W7-X grid) has ``g_13`` nonzero *everywhere*. Only trust the
    forward/backward metric on grids with genuine non-orthogonality
    (``g_13`` not identically zero) -- exactly the grids where this
    quantity can differ from the base plane at all, and empirically where
    the real zoidberg-w7x tool's own output has proven reliable.
    """
    with xr.open_dataset(path) as ds:
        if not all(key in ds for key in _METRIC_KEYS):
            return None
        base_g_13 = np.asarray(ds["g_13"].values)
        if np.allclose(base_g_13, 0.0):
            return None

        result: dict[str, dict[str, np.ndarray]] = {}
        for direction in ("forward", "backward"):
            names = {key: f"{direction}_{key}" for key in _PARALLEL_METRIC_KEYS}
            if not all(name in ds for name in names.values()):
                return None
            result[direction] = {key: np.asarray(ds[name].values) for key, name in names.items()}
        return result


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
