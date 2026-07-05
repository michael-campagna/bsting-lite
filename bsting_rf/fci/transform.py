"""Builds the static, precomputed FCI parallel-transport maps: per-offset
16-tap gather indices + weights (fci/interpolation.py), plus boundary masks.

Ported from ``BOUT-dev/src/mesh/parallel/fci.cxx`` (``FCIMap``), specifically
the parts of ``XZHermiteSplineBase::calcWeights`` that build ``i_corn``,
``k_corner``, ``t_x``, ``t_z`` from ``xt_prime``/``zt_prime`` -- the actual
16-tap weight math lives in ``fci/interpolation.py``.

This runs once at grid-load time (plain NumPy, not jitted); the resulting
tables are converted to ``jnp.ndarray`` for use in the per-RHS-call
``apply_fci_interp``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from bsting_rf.fci.interpolation import OFFSETS, apply_fci_interp, hermite_taps
from bsting_rf.grid.gridfile import RawGrid


@dataclass(frozen=True)
class FCIMap:
    """Precomputed 16-tap gather/weight table for one y-offset (+1 or -1)."""

    gather_idx: jnp.ndarray  # (nx, ny, nz, 16) int32, flat index into f.reshape(-1)
    weights: jnp.ndarray  # (nx, ny, nz, 16)
    is_boundary: jnp.ndarray  # (nx, ny, nz) bool -- no valid interpolated neighbour
    # here: either the traced field line left the domain in x (xt_prime outside
    # [xstart, xend]), or there is no y+offset plane at all (edge of the y array).
    # sheath_boundary_parallel (not this module) is responsible for what to do at
    # these points -- interpolated values there should not be trusted.


def _corner_and_fraction(t_prime: np.ndarray, lo: int, hi: int, periodic: bool, n: int):
    """floor + fractional part of t_prime, with BOUT++'s exact boundary clamp
    (hermite_spline_xz.cxx: i_corn >= xend -> i_corn = xend-1, t=1.0; i_corn <
    xstart -> i_corn = xstart, t=0.0). Periodic (z) wraps instead of clamping,
    and never counts as a domain-boundary crossing.
    """
    corner = np.floor(t_prime).astype(np.int64)
    frac = t_prime - corner

    if periodic:
        corner = ((corner % n) + n) % n
        out_of_domain = np.zeros_like(t_prime, dtype=bool)
        return corner, frac, out_of_domain

    out_of_domain = (corner < lo) | (corner >= hi)
    frac = np.where(corner >= hi, 1.0, frac)
    frac = np.where(corner < lo, 0.0, frac)
    corner = np.where(corner >= hi, hi - 1, corner)
    corner = np.where(corner < lo, lo, corner)
    return corner, frac, out_of_domain


def _build_map(grid: RawGrid, offset: int, y_periodic: bool = True) -> FCIMap:
    """y_periodic=True (the default) matches Zoidberg's own convention:
    write_maps always sets ixseps1 = ixseps2 = nx + 1 (see zoidberg.py),
    i.e. FCI grids are always fully periodic in y by construction -- there
    is no "open field line hits a y-array edge" case. Confirmed directly
    against a real hermes-3 run: its has_bndry_yup/has_bndry_ydown
    diagnostics are False everywhere on a grid whose field lines never
    leave the domain in x, even at the y=0/y=ny-1 planes. The only actual
    parallel-boundary condition is the field line leaving the domain in x
    (a real wall/divertor hit) -- so is_boundary is purely x_out_of_domain
    when y_periodic. A non-periodic y is kept as an option (not currently
    exercised by any validated case) in case a future grid genuinely needs
    it.
    """
    xt_prime = grid.forward_xt_prime if offset > 0 else grid.backward_xt_prime
    zt_prime = grid.forward_zt_prime if offset > 0 else grid.backward_zt_prime

    nx, ny, nz = grid.nx, grid.ny, grid.nz
    xstart, xend = grid.mxg, nx - grid.mxg  # xend here is exclusive (BOUT++'s xend+1)

    i_corn, t_x, x_out_of_domain = _corner_and_fraction(
        xt_prime, xstart, xend, periodic=False, n=nx
    )
    k_corner, t_z, _ = _corner_and_fraction(zt_prime, 0, nz, periodic=True, n=nz)

    y_idx = np.arange(ny).reshape(1, ny, 1)
    y_shifted = y_idx + offset
    if y_periodic:
        y_out_of_range = np.zeros((1, ny, 1), dtype=bool)
        y_shifted_clipped = ((y_shifted % ny) + ny) % ny
    else:
        y_out_of_range = (y_shifted < 0) | (y_shifted >= ny)
        y_shifted_clipped = np.clip(y_shifted, 0, ny - 1)
    y_shifted_clipped = np.broadcast_to(y_shifted_clipped, (nx, ny, nz))

    w_x = np.asarray(hermite_taps(jnp.asarray(t_x)))  # (nx, ny, nz, 4)
    w_z = np.asarray(hermite_taps(jnp.asarray(t_z)))  # (nx, ny, nz, 4)
    weights = (w_x[..., :, None] * w_z[..., None, :]).reshape(nx, ny, nz, 16)

    x_offsets = np.array(OFFSETS)
    z_offsets = np.array(OFFSETS)
    x_idx = np.clip(i_corn[..., None] + x_offsets, 0, nx - 1)  # (nx,ny,nz,4)
    z_idx = (k_corner[..., None] + z_offsets) % nz  # (nx,ny,nz,4)

    x_idx_full = np.broadcast_to(x_idx[..., :, None], (nx, ny, nz, 4, 4))
    z_idx_full = np.broadcast_to(z_idx[..., None, :], (nx, ny, nz, 4, 4))
    y_idx_full = np.broadcast_to(
        y_shifted_clipped[..., None, None], (nx, ny, nz, 4, 4)
    )

    gather_idx = ((x_idx_full * ny) + y_idx_full) * nz + z_idx_full
    gather_idx = gather_idx.reshape(nx, ny, nz, 16)

    is_boundary = x_out_of_domain | y_out_of_range

    return FCIMap(
        gather_idx=jnp.asarray(gather_idx, dtype=jnp.int32),
        weights=jnp.asarray(weights),
        is_boundary=jnp.asarray(is_boundary),
    )


@dataclass(frozen=True)
class FCITransform:
    forward: FCIMap
    backward: FCIMap


def build_fci_transform(grid: RawGrid, y_periodic: bool = True) -> FCITransform:
    return FCITransform(
        forward=_build_map(grid, +1, y_periodic=y_periodic),
        backward=_build_map(grid, -1, y_periodic=y_periodic),
    )


def yup(f: jnp.ndarray, transform: FCITransform) -> jnp.ndarray:
    """f.yup(): f interpolated onto the field line's landing point one y-cell
    forward. Values at transform.forward.is_boundary should not be trusted --
    that's sheath_boundary_parallel's job, not this function's."""
    return apply_fci_interp(f, transform.forward.gather_idx, transform.forward.weights)


def ydown(f: jnp.ndarray, transform: FCITransform) -> jnp.ndarray:
    """f.ydown(): as yup(), but one y-cell backward."""
    return apply_fci_interp(f, transform.backward.gather_idx, transform.backward.weights)
