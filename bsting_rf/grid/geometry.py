"""Metric tensor and Jacobian, recomputed from primitive grid geometry.

Per the plan, bsting_rf does not trust whatever ``g11``/``g_22``/``J``/etc.
Zoidberg (or an externally-supplied production grid file) happens to write --
production stellarator grids referenced by hermes-3 aren't guaranteed to come
from a generator with the same conventions or accuracy, so this module
rebuilds the metric directly from the embedding geometry ``R(x, y, z)``,
``Z(x, y, z)``.

Coordinate conventions (matching Zoidberg/BOUT++ FCI grids): ``x`` is a
radial-like flux label, ``z`` is a binormal/poloidal-like coordinate, both
spanning a poloidal (R, Z) cross-section at fixed ``y``; ``y`` is the
field-line-following, toroidal-angle-like coordinate.

Poloidal-plane covariant metric (``g_xx``, ``g_xz``, ``g_zz``) follows
directly and exactly from finite differences of ``R``, ``Z`` with respect to
``x`` and ``z`` at fixed ``y`` -- a standard 2D curvilinear embedding metric,
independent of any field-line data.

Parallel metric ``g_yy`` is approximated from the single-hop forward field-line
trace already stored in the grid file (``forward_R``, ``forward_Z``): the
chord+toroidal-arc length between a point and its traced landing point one
y-cell forward, divided by the y step. This is a first-order approximation --
Zoidberg's own metric computation refines this with sub-stepping
(``refine_parallel_integral``) for better accuracy along the curved field
line. Cross terms ``g_xy``/``g_yz`` (mixing the poloidal plane with the
parallel direction, generally nonzero for a non-orthogonal FCI grid) are set
to zero for now -- a documented approximation to be refined once validation
(milestone M1) shows whether they matter at the grid resolutions in use.

Everything here runs once at grid-load time (plain NumPy), not inside any
jitted per-step code path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bsting_rf.grid.gridfile import RawGrid


def _central_diff_x(f: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """d f / d x via central differences, assuming locally-uniform dx.

    One-sided (first-order) at the radial boundary.
    """
    out = np.empty_like(f)
    out[1:-1] = (f[2:] - f[:-2]) / (2.0 * dx[1:-1])
    out[0] = (f[1] - f[0]) / dx[0]
    out[-1] = (f[-1] - f[-2]) / dx[-1]
    return out


def _central_diff_z(f: np.ndarray, dz: np.ndarray) -> np.ndarray:
    """d f / d z via central differences, periodic in z."""
    f_plus = np.roll(f, -1, axis=2)
    f_minus = np.roll(f, 1, axis=2)
    return (f_plus - f_minus) / (2.0 * dz)


@dataclass(frozen=True)
class Geometry:
    nx: int
    ny: int
    nz: int
    mxg: int
    myg: int

    # Covariant metric tensor components g_{ij}
    g_11: np.ndarray
    g_22: np.ndarray
    g_33: np.ndarray
    g_12: np.ndarray
    g_13: np.ndarray
    g_23: np.ndarray

    # Contravariant metric tensor components g^{ij}
    g11: np.ndarray
    g22: np.ndarray
    g33: np.ndarray
    g12: np.ndarray
    g13: np.ndarray
    g23: np.ndarray

    J: np.ndarray  # Jacobian, sqrt(det(g_{ij}))
    Bxy: np.ndarray  # magnetic field magnitude, read from file (see gridfile.py)

    dx: np.ndarray
    dy: np.ndarray
    dz: np.ndarray


def _poloidal_covariant_metric(grid: RawGrid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dR_dx = _central_diff_x(grid.R, grid.dx)
    dZ_dx = _central_diff_x(grid.Z, grid.dx)
    dR_dz = _central_diff_z(grid.R, grid.dz)
    dZ_dz = _central_diff_z(grid.Z, grid.dz)

    g_xx = dR_dx**2 + dZ_dx**2
    g_xz = dR_dx * dR_dz + dZ_dx * dZ_dz
    g_zz = dR_dz**2 + dZ_dz**2
    return g_xx, g_xz, g_zz


def _parallel_covariant_metric(grid: RawGrid) -> np.ndarray:
    """g_yy via the single-hop forward field-line trace (see module docstring)."""
    dR = grid.forward_R - grid.R
    dZ = grid.forward_Z - grid.Z
    R_avg = 0.5 * (grid.R + grid.forward_R)
    dphi = grid.dy  # y is the toroidal-angle-like coordinate; forward is one dy step
    arc_length_sq = dR**2 + dZ**2 + (R_avg * dphi) ** 2
    return arc_length_sq / grid.dy**2


def _invert_metric(g_cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Given g_{ij} stacked as (..., 3, 3), return (g^{ij}, sqrt(det g_{ij}))."""
    det = np.linalg.det(g_cov)
    jacobian = np.sqrt(np.abs(det))
    g_contra = np.linalg.inv(g_cov)
    return g_contra, jacobian


def build_geometry(grid: RawGrid) -> Geometry:
    g_xx, g_xz, g_zz = _poloidal_covariant_metric(grid)
    g_yy = _parallel_covariant_metric(grid)
    g_xy = np.zeros_like(g_xx)
    g_yz = np.zeros_like(g_xx)

    # Assemble g_{ij} as (nx, ny, nz, 3, 3) for a batched per-point inverse.
    shape = g_xx.shape
    g_cov = np.zeros(shape + (3, 3))
    g_cov[..., 0, 0] = g_xx
    g_cov[..., 1, 1] = g_yy
    g_cov[..., 2, 2] = g_zz
    g_cov[..., 0, 2] = g_cov[..., 2, 0] = g_xz
    g_cov[..., 0, 1] = g_cov[..., 1, 0] = g_xy
    g_cov[..., 1, 2] = g_cov[..., 2, 1] = g_yz

    g_contra, jacobian = _invert_metric(g_cov)

    return Geometry(
        nx=grid.nx,
        ny=grid.ny,
        nz=grid.nz,
        mxg=grid.mxg,
        myg=grid.myg,
        g_11=g_xx,
        g_22=g_yy,
        g_33=g_zz,
        g_12=g_xy,
        g_13=g_xz,
        g_23=g_yz,
        g11=g_contra[..., 0, 0],
        g22=g_contra[..., 1, 1],
        g33=g_contra[..., 2, 2],
        g12=g_contra[..., 0, 1],
        g13=g_contra[..., 0, 2],
        g23=g_contra[..., 1, 2],
        J=jacobian,
        Bxy=grid.Bxy,
        dx=grid.dx,
        dy=grid.dy,
        dz=grid.dz,
    )
