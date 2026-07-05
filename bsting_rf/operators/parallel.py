"""Parallel differential operators, ported from BOUT-dev's ``difops.cxx`` /
``coordinates.cxx``. FCI-only paths -- the tokamak/no-parallel-slices
branches are simply not ported, since FCI always has parallel slices.

Each function takes explicit ``f_up``/``f_down`` (the caller's
``fci.transform.yup``/``ydown`` results) rather than a ``Field3D`` with
``.yup()``/``.ydown()`` methods, and explicit geometry arrays instead of a
``Coordinates`` object.

Confirmed from source (not re-derived):

- ``Coordinates::Grad_par(f) = DDY(f) * invSg()``, where
  ``invSg = 1/sqrt(g_22)`` and ``DDY(f) = index_DDY(f) / dy`` with
  ``index_DDY`` a central difference over yup/ydown
  (``src/sys/derivs.cxx``, ``coordinates.cxx``). So
  ``Grad_par(f) = (f_up - f_down) / (2 * dy * sqrt(g_22))``.
- The two-argument free function ``Div_par(f, v)`` (``difops.cxx``, used for
  advective parallel flux divergence -- what ``evolve_density`` needs) uses
  the real, file-read ``Bxy`` directly (not a metric-derived quantity):
  ``Div_par(f, v) = Bxy * (f_up*v_up/Bxy_up - f_down*v_down/Bxy_down) /
  (2 * dy * sqrt(g_22))``. ``Bxy_up``/``Bxy_down`` are ``Bxy`` interpolated
  via the *same* FCI machinery as any other field -- there is no separate
  ``forward_Bxy`` needed from the grid file.
- The single-argument ``Coordinates::Div_par(f)`` (used inside
  ``Div_par_K_Grad_par`` for conduction terms) is a genuinely different
  formula, using ``sqrt(g_22)/J`` internally rather than the file's ``Bxy``
  -- deferred to when ``evolve_pressure``/conduction is ported (group 2),
  since it requires interpolating a *composite* field (``f * J /
  sqrt(g_22)``) via yup/ydown as a whole, not composing separately-
  interpolated pieces -- worth getting right deliberately rather than
  rushing alongside this group's operators.
"""

from __future__ import annotations

import jax.numpy as jnp


def grad_par(f_up: jnp.ndarray, f_down: jnp.ndarray, dy: jnp.ndarray, g_22: jnp.ndarray) -> jnp.ndarray:
    """b.grad(f), the parallel gradient of a scalar field."""
    return (f_up - f_down) / (2.0 * dy * jnp.sqrt(g_22))


def div_par(
    f_up: jnp.ndarray,
    f_down: jnp.ndarray,
    v_up: jnp.ndarray,
    v_down: jnp.ndarray,
    Bxy: jnp.ndarray,
    Bxy_up: jnp.ndarray,
    Bxy_down: jnp.ndarray,
    dy: jnp.ndarray,
    g_22: jnp.ndarray,
) -> jnp.ndarray:
    """Advective parallel flux divergence div(v_par * f), e.g. the parallel
    advection term in evolve_density (f=density, v=parallel velocity). Only
    the yup/ydown values of f and v enter the formula -- their base-plane
    values don't appear (matches difops.cxx exactly).
    """
    return (
        Bxy
        * ((f_up * v_up / Bxy_up) - (f_down * v_down / Bxy_down))
        / (2.0 * dy * jnp.sqrt(g_22))
    )
