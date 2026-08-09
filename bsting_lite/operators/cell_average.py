"""``cellAverage`` (hermes-3's ``integrate.hxx``): Simpson's-rule Y-sub-cell
integration of a nonlinear function of several fields, using the MC
(Monotonised Central) slope limiter (``hermes::Limiter``, hermes-3's own
build default -- confirmed from the generated ``hermes_build_config.hxx``,
``using Limiter=FV::MC``) to reconstruct left/right cell-edge values.

Used by ``physics/fixed_fraction_radiation.py`` to evaluate
``Ne*Ni*cooling_curve(Te)`` more accurately than a plain pointwise
evaluation, since these cooling curves are strongly nonlinear in Te.

Confirmed from source (not assumed): ``i.yp()``/``i.ym()`` in the real C++
are plain array-index Y-neighbors (``BoutMesh``'s ordinary index
iteration), NOT the FCI-interpolated field-line-following ``yup()``/
``ydown()`` used everywhere else in this project's y-derivative operators
-- ``cellAverage`` is a purely local, per-index cell-volume refinement, not
a parallel-transport operator, so it does not go through ``fci/transform.py``
at all. Implemented here via plain ``jnp.roll`` on the y axis (axis 1).

Y-boundary handling: bsting_lite's own arrays carry no Y guard cells (only X
does, via ``mxg`` -- see the project plan's "Boundary convention" note; Y
boundaries are handled entirely through the FCI yup/ydown+is_boundary
machinery elsewhere, not stored guard cells), so ``jnp.roll``'s wraparound
at y=0/y=ny-1 is not physically meaningful there -- callers must exclude
those points the same way every other curved-grid validation in this
project already excludes boundary-adjacent points from its comparison mask.
"""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp


def _mc_limiter(c: jnp.ndarray, m: jnp.ndarray, p: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Monotonised Central (MC, Van Leer) slope limiter -- ported from
    ``fv_ops.hxx::MC`` exactly. Returns (L, R), the reconstructed left/right
    cell-edge values."""
    a = 2.0 * (p - c)
    b = 0.5 * (p - m)
    c_ = 2.0 * (c - m)
    different_signs = (a * b <= 0.0) | (a * c_ <= 0.0)
    magnitude = jnp.minimum(jnp.abs(a), jnp.minimum(jnp.abs(b), jnp.abs(c_)))
    slope = jnp.where(different_signs, 0.0, jnp.sign(a) * magnitude)
    return c - 0.5 * slope, c + 0.5 * slope


def cell_average(func: Callable[..., jnp.ndarray], J: jnp.ndarray, *fields: jnp.ndarray) -> jnp.ndarray:
    """Ported from ``integrate.hxx::cellAverage`` -- Simpson's rule in Y
    using MC-limiter-reconstructed cell-edge values:

        result = (4/6)*func(*center) + (J+J_ym)/(12*J)*func(*left)
                 + (J+J_yp)/(12*J)*func(*right)

    where ``left``/``right`` are each field's own MC-limiter L/R
    reconstruction from its (center, y-1, y+1) triple -- each field
    reconstructed independently, matching the real C++'s parameter-pack
    expansion (``cellLeft<CellEdges>(args[i], args[ym], args[yp])...``).

    ``fields`` are (x, y, z) arrays, y = axis 1. See module docstring for
    the Y-boundary caveat (wraparound at y=0/y=ny-1 is not physical --
    exclude those points from any comparison).
    """
    center = fields
    ym = tuple(jnp.roll(f, 1, axis=1) for f in fields)
    yp = tuple(jnp.roll(f, -1, axis=1) for f in fields)

    left, right = [], []
    for c, m, p in zip(center, ym, yp):
        L, R = _mc_limiter(c, m, p)
        left.append(L)
        right.append(R)

    J_ym = jnp.roll(J, 1, axis=1)
    J_yp = jnp.roll(J, -1, axis=1)

    return (
        (4.0 / 6.0) * func(*center)
        + (J + J_ym) / (12.0 * J) * func(*left)
        + (J + J_yp) / (12.0 * J) * func(*right)
    )
