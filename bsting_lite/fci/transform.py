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

import jax
import jax.numpy as jnp
import numpy as np

from bsting_lite.fci.interpolation import OFFSETS, apply_fci_interp, hermite_taps
from bsting_lite.grid.gridfile import RawGrid


@dataclass(frozen=True)
class FCIMap:
    """Precomputed 16-tap gather/weight table for one y-offset (+1 or -1).

    Registered as a JAX pytree (task #212 follow-up, see RhsArgs's docstring
    in physics/rhs.py) -- all four fields are arrays, no static metadata."""

    gather_idx: jnp.ndarray  # (nx, ny, nz, 16) int32, flat index into f.reshape(-1)
    weights: jnp.ndarray  # (nx, ny, nz, 16)
    is_boundary: jnp.ndarray  # (nx, ny, nz) bool -- no valid interpolated neighbour
    # here: either the traced field line left the domain in x (xt_prime outside
    # [xstart, xend]), or there is no y+offset plane at all (edge of the y array).
    # sheath_boundary_parallel (not this module) is responsible for what to do at
    # these points -- interpolated values there should not be trusted.
    is_boundary_outer: jnp.ndarray  # (nx, ny, nz) bool -- subset of is_boundary
    # where the field line left the domain through the OUTER x edge (xt_prime >
    # xend), i.e. a real wall/divertor crossing. hermes-3's own
    # ``YBoundary::init()`` (yboundary_regions.hxx) only ever registers OUTER-x
    # parallel-boundary regions into sheath_boundary_parallel.cxx's
    # ``iter_regions`` -- ``inner_x`` defaults to ``false`` and nothing in this
    # project's validated configs enables it, so INNER-x crossings (xt_prime <
    # xstart) are never touched by that component in real hermes-3, even though
    # they're still genuine ``is_boundary`` points for FCI-interpolation-
    # validity purposes. Found 2026-07-18 (task #136): every inner-boundary
    # crossing at an interior (non-guard-cell) x on the W7-X production grid
    # occurs at x=mxg (the innermost physical radial ring) -- exactly where a
    # ~0.214 max-abs-diff residual in ddt(NVe) had been concentrating.
    # Restricting sheath_boundary_parallel's own corrections (phi guard cell,
    # evolve_momentum's Nlim/V/P ``*_bndry`` overrides, electron heat flux) to
    # this outer-only flag cut that residual to ~7.2e-2; see rhs.py's
    # ``_apply_sheath_boundary``/``_apply_exb_drift`` and evolve_momentum.py
    # for the other half of this fix (the ``double_outer`` O1 fallback).


# Task #212 follow-up: registered as a JAX pytree (see RhsArgs's docstring
# in physics/rhs.py) -- all four fields are arrays, no static metadata.
jax.tree_util.register_dataclass(
    FCIMap,
    data_fields=["gather_idx", "weights", "is_boundary", "is_boundary_outer"],
    meta_fields=[],
)


def _corner_and_fraction(t_prime: np.ndarray, lo: int, hi: int, periodic: bool, n: int):
    """floor + fractional part of t_prime, with BOUT++'s exact boundary clamp
    (hermite_spline_xz.cxx: i_corn >= xend -> i_corn = xend-1, t=1.0; i_corn <
    xstart -> i_corn = xstart, t=0.0). Periodic (z) wraps instead of clamping,
    and never counts as a domain-boundary crossing.

    ``out_of_domain`` (x only) is evaluated on the *raw* ``t_prime`` value
    against ``[xstart, xend]`` -- exactly ``fci.cxx``'s own
    ``(xt_prime[i] >= xstart) and (xt_prime[i] <= xend)`` continue-if-not-
    boundary check (``xend = hi - 1`` here), NOT on the floored corner index.
    Found 2026-07-06 testing on a real curved production grid (hermes-3's
    own tests/integrated/fci-example-1, zoidberg-w7x W7-X_smooth.nc): on
    every straight-slab MMS test grid used up to that point, no field line
    ever actually left the domain in x, so this distinction was invisible.
    On a real grid it matters a lot -- a point with e.g. ``t_prime =
    xend - 0.5`` (a fractional value strictly between the last two valid
    grid points) floors to corner ``xend - 1 < hi``, so the old
    floor-then-compare check wrongly called it interior, when hermes-3
    itself already treats it as a real sheath/wall boundary crossing
    (``sheath_boundary_parallel``'s job, not plain FCI interpolation) --
    causing ddt() to differ by O(1) at those points once compared against a
    real hermes-3 run with actual x-boundary crossings.
    """
    corner = np.floor(t_prime).astype(np.int64)
    frac = t_prime - corner

    if periodic:
        corner = ((corner % n) + n) % n
        out_of_domain = np.zeros_like(t_prime, dtype=bool)
        return corner, frac, out_of_domain

    xend = hi - 1
    out_of_domain = (t_prime < lo) | (t_prime > xend)
    # BOUT-dev's own clamp (hermite_spline_xz.cxx) triggers at `i_corn >=
    # xend` (not `>= hi`) and snaps to `xend - 1`, one cell lower than this
    # function's `hi - 1` -- found 2026-07-06 by observing a curved-grid
    # ~1e-9 ddt() floor that was 100% correlated with points whose 4-tap
    # stencil reaches into an x guard cell, even though the guard-cell
    # *values* themselves were confirmed bit-identical to hermes-3's own.
    # For `corner == xend` exactly, the old code left it unclamped with its
    # natural (nonzero) fractional t_x, giving a stencil that reaches two
    # cells past the last interior point (into two guard cells) instead of
    # BOUT-dev's clamped one-sided stencil (t_x=1.0, reaching only one).
    frac = np.where(corner >= xend, 1.0, frac)
    frac = np.where(corner < lo, 0.0, frac)
    corner = np.where(corner >= xend, xend - 1, corner)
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
    # outer-x crossing only (xt_prime > xend - 1, matching _corner_and_fraction's
    # own internal `xend = hi - 1` convention) -- see FCIMap.is_boundary_outer's
    # docstring for why this distinction matters.
    x_out_of_domain_outer = xt_prime > (xend - 1)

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
    is_boundary_outer = (x_out_of_domain & x_out_of_domain_outer) | y_out_of_range

    return FCIMap(
        gather_idx=jnp.asarray(gather_idx, dtype=jnp.int32),
        weights=jnp.asarray(weights),
        is_boundary=jnp.asarray(is_boundary),
        is_boundary_outer=jnp.asarray(is_boundary_outer),
    )


@dataclass(frozen=True)
class FCITransform:
    forward: FCIMap
    backward: FCIMap


jax.tree_util.register_dataclass(FCITransform, data_fields=["forward", "backward"], meta_fields=[])


def build_fci_transform(grid: RawGrid, y_periodic: bool = True) -> FCITransform:
    return FCITransform(
        forward=_build_map(grid, +1, y_periodic=y_periodic),
        backward=_build_map(grid, -1, y_periodic=y_periodic),
    )


def yup(f: jnp.ndarray, transform: FCITransform, monotonic: bool = False) -> jnp.ndarray:
    """f.yup(): f interpolated onto the field line's landing point one y-cell
    forward. Values at transform.forward.is_boundary should not be trusted --
    that's sheath_boundary_parallel's job, not this function's.

    ``monotonic``: see ``fci/interpolation.py::apply_fci_interp``'s docstring
    (task #214) -- ports BOUT-dev's opt-in ``XZMonotonicHermiteSpline``.
    """
    return apply_fci_interp(
        f, transform.forward.gather_idx, transform.forward.weights, monotonic=monotonic
    )


def ydown(f: jnp.ndarray, transform: FCITransform, monotonic: bool = False) -> jnp.ndarray:
    """f.ydown(): as yup(), but one y-cell backward."""
    return apply_fci_interp(
        f, transform.backward.gather_idx, transform.backward.weights, monotonic=monotonic
    )
