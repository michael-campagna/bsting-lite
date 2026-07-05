"""Bicubic Hermite-spline interpolation, ported from
``BOUT-dev/src/mesh/interpolation/hermite_spline_xz.cxx``
(``XZHermiteSplineBase::calcWeights``/``interpolate``, the ``USE_NEW_WEIGHTS``
path, which is the BOUT++ default).

The 16-tap stencil weight for offsets ``(dx, dz) in {-1,0,1,2}^2`` relative to
the interpolation cell's lower corner is a **separable** rank-1 outer product
``W_x[dx] * W_z[dz]`` -- derived here by hand from the standard cubic Hermite
basis functions plus a central-difference approximation of the derivative
terms (exactly what BOUT++'s "legacy" interpolate() path does explicitly via
DDX/DDZ/DDXDZ), then verified to reproduce BOUT++'s literal hand-expanded
``newWeights[...]`` assembly (the fast path it actually runs) tap-by-tap, and
independently cross-checked against a second function in the same file,
``getWeightsForYApproximation``, which returns exactly the ``W_z`` vector
below for its 4 z-taps. Given how easy this is to get subtly wrong, both
cross-checks matter more than either alone.

Cubic Hermite basis (``t`` the fractional part of the field-line landing
index within a cell):
    h00(t) =  2t^3 - 3t^2 + 1      (value at left corner)
    h01(t) = -2t^3 + 3t^2          (value at right corner)
    h10(t) =  t(1-t)^2             (derivative at left corner)
    h11(t) =  t^3 - t^2            (derivative at right corner)

BOUT++ approximates the derivative at a corner by a central difference of
neighbouring values (e.g. fx[ic] = (f[ic+1] - f[ic-1]) / 2), which folds the
h10/h11 terms into the four raw-value taps at offsets {-1, 0, 1, 2}, giving:
    W(t) = [-h10(t)/2, h00(t) - h11(t)/2, h01(t) + h10(t)/2, h11(t)/2]
for offsets [-1, 0, 1, 2] respectively. The full 2D weight is the outer
product ``W(t_x) outer W(t_z)``.
"""

from __future__ import annotations

import jax.numpy as jnp

OFFSETS = (-1, 0, 1, 2)


def hermite_basis(t):
    """h00, h01, h10, h11 for fractional coordinate t in [0, 1]."""
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h01 = -2.0 * t3 + 3.0 * t2
    h10 = t * (1.0 - t) * (1.0 - t)
    h11 = t3 - t2
    return h00, h01, h10, h11


def hermite_taps(t):
    """W(t): length-4 (..., 4) weight vector for offsets (-1, 0, 1, 2)."""
    h00, h01, h10, h11 = hermite_basis(t)
    return jnp.stack(
        [-0.5 * h10, h00 - 0.5 * h11, h01 + 0.5 * h10, 0.5 * h11], axis=-1
    )


def apply_fci_interp(f: jnp.ndarray, gather_idx: jnp.ndarray, weights: jnp.ndarray) -> jnp.ndarray:
    """Apply a precomputed 16-tap gather+weight table (see fci/transform.py).

    f: (nx, ny, nz). gather_idx/weights: (nx, ny, nz, 16), flat indices into
    f.reshape(-1). Returns (nx, ny, nz). Pure gather + weighted sum -- no
    Python loops, jit/vmap-safe.
    """
    flat = f.reshape(-1)
    gathered = flat[gather_idx]
    return jnp.sum(gathered * weights, axis=-1)
