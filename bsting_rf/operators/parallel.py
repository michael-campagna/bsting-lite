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
- The single-argument ``Coordinates::Div_par(f)`` (``coordinates.cxx``, used
  by ``evolve_pressure``'s ``p_div_v`` "work done" term -- NOT the same
  formula as the two-argument ``Div_par(f, v)`` above) is
  ``sqrt(g_22)/J * Grad_par(f * J / sqrt(g_22))``. The naive reading requires
  interpolating the *composite* field ``f * J / sqrt(g_22)`` via yup/ydown as
  a whole, but since ``J``/``g_22`` themselves carry their own FCI parallel
  slices (confirmed: ``hermes-3.cxx``'s normalization block scales
  ``coord->g_22`` by a constant and notes "Arithmetic operators modify
  yup/down fields if present" -- i.e. metric fields get FCI-interpolated at
  mesh-init exactly like physics fields), ``(f * J / sqrt(g_22)).yup() ==
  f.yup() * J.yup() / sqrt(g_22.yup())``. Substituting into ``Grad_par`` and
  simplifying (the ``sqrt(g_22)`` and centre-cell ``f`` terms cancel
  entirely, since ``Grad_par`` only ever uses ``f_up``/``f_down``) gives
  ``div_par_single`` below, which never needs ``f`` itself -- only its
  up/down FCI-interpolated values and the correspondingly up/down-
  interpolated ``J``/``g_22``.
- ``FV::Div_par_fvv`` (hermes-3's own ``include/div_ops.hxx``, NOT BOUT-dev's
  ``fv_ops.hxx``) computes ``Div_par(f v v)`` -- used specifically for the
  momentum equation's advection term (advecting momentum by velocity,
  keeping ``f`` and ``v`` un-multiplied before interpolation so they stay
  consistent with the density/pressure equations' own advection). Unlike
  ``Div_par_mod`` (operators/finite_volume.py), its FCI branch always
  includes a fixed numerical-dissipation penalty term (no
  ``dissipative`` on/off choice) -- the docstring in hermes-3's own source
  calls it "very dissipative" by design, since a nonlinear v^2 flux needs
  real stabilization. It also uses the plain metric denominator
  (``2*dy*sqrt(g_22)``) like ``Div_par``/``Grad_par`` above, not the
  finite-volume ``cellarea``/``cellvolume`` geometry ``Div_par_mod`` uses.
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


def div_par_single(
    f_up: jnp.ndarray,
    f_down: jnp.ndarray,
    J_up: jnp.ndarray,
    J_down: jnp.ndarray,
    g_22_up: jnp.ndarray,
    g_22_down: jnp.ndarray,
    dy: jnp.ndarray,
    J: jnp.ndarray,
) -> jnp.ndarray:
    """Coordinates::Div_par(f), the single-argument form -- see module
    docstring for the derivation. ``g_22_up``/``g_22_down``/``J_up``/
    ``J_down`` are ``g_22``/``J`` *at* the field-line landing point --
    prefer ``geometry.g_22_up/down``/``geometry.J_up/down`` (trusted from
    the grid file's own ``forward_``/``backward_`` metric components) over
    FCI-interpolating the base-plane ``geometry.g_22``/``geometry.J``
    yourself (``yup(geometry.J, transform)`` etc.) -- confirmed 2026-07-06
    that these are NOT equivalent on a genuinely curved grid (real
    hermes-3 never obtains parallel metric slices by interpolation; see
    ``grid/gridfile.py::load_parallel_metric_fields``), only coincidentally
    equal on shear-free straight-slab grids where g_22 barely varies along
    y. Only fall back to the FCI-interpolated approximation when the grid
    file lacks the forward/backward metric fields (``geometry.g_22_up is
    None``).
    """
    f_B_up = f_up * J_up / jnp.sqrt(g_22_up)
    f_B_down = f_down * J_down / jnp.sqrt(g_22_down)
    return (f_B_up - f_B_down) / (2.0 * dy * J)


def div_par_fvv(
    f: jnp.ndarray,
    f_up: jnp.ndarray,
    f_down: jnp.ndarray,
    v: jnp.ndarray,
    v_up: jnp.ndarray,
    v_down: jnp.ndarray,
    wave_speed: jnp.ndarray,
    Bxy: jnp.ndarray,
    Bxy_up: jnp.ndarray,
    Bxy_down: jnp.ndarray,
    dy: jnp.ndarray,
    g_22: jnp.ndarray,
) -> jnp.ndarray:
    """Div_par(f v v), ported from hermes-3's include/div_ops.hxx
    (FCI branch). Used for the momentum equation's advection term
    (f = density, v = parallel velocity).
    """
    amax = jnp.maximum(jnp.maximum(wave_speed, jnp.abs(v)), jnp.maximum(jnp.abs(v_up), jnp.abs(v_down)))
    return (
        Bxy
        * (
            (f_up * v_up * v_up / Bxy_up)
            - (f_down * v_down * v_down / Bxy_down)
            + amax * (f + f_up) * (v - v_up) / (Bxy + Bxy_up)
            + amax * (f + f_down) * (v - v_down) / (Bxy + Bxy_down)
        )
        / (2.0 * dy * jnp.sqrt(g_22))
    )
