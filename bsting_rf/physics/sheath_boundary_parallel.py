"""FCI sheath boundary condition, ported from hermes-3's
sheath_boundary_parallel.cxx. Scope: the default (Ge=0, sin_alpha=1,
wall_potential=0, floor_potential=true, sheath_extrapolate=true,
always_zero_current -- no vorticity/phi yet) case exercised by hermes-3's
own tests/integrated/1D-sheathtest-fci.

Key facts traced directly from source, not inferred:

- ``length()`` (the fractional distance from the last interior cell to the
  sheath crossing) is a CONSTANT 0.5 for single-step (+-1) parallel slices --
  confirmed from fci.cxx: ``std::abs(offset) - 0.5`` with offset = +-1. This
  collapses BOUT-dev's general fractional-position machinery
  (parallel_boundary_region.hxx) to simple fixed-weight formulas:
    interpolate_sheath_o1(f) = 0.5*ythis(f) + 0.5*ynext(f)
    extrapolate_sheath_o2(f) = 1.5*ythis(f) - 0.5*yprev(f)
    extrapolate_grad_o2(f)   = ythis(f) - ynext(f)   (needs ynext already set)
    dirichlet_o2(value)      = 2*value - ythis(f)     (solves for the guard
        value that makes interpolate_sheath_o1 equal `value` exactly)
  where, relative to a boundary-flagged point (x, y, z) with direction `dir`
  (+1 forward / -1 backward): ythis(f) = f itself at that point; yprev(f) is
  the *opposite*-direction interpolation at that same point (ydown(f) for a
  forward boundary, yup(f) for a backward one); ynext(f) is the value being
  solved for -- the replacement for yup(f)/ydown(f) at that point.
- ``limitFree(f)``: positivity-preserving extrapolation --
  ``ynext(f) = ythis(f) * scale``, where ``scale = yprev(f) < ythis(f) ? 1 :
  (yprev(f) < 1e-10 ? 1 : ythis(f)/yprev(f))`` (cap growth into the
  boundary; else continue the same decreasing ratio).
- The ion Bohm velocity (dominant physics, no ordering subtleties):
  ``V_sheath = dir * sqrt(clip((adiabatic*Ti_sh + Z*s_i*Te_sh*grad_ne/grad_ni)
  / A, 0, 100))``, with ``s_i = clip(Ni_sh/max(Ne_sh,1e-10), 0, 1)``.
- Simplification (documented, not a formula error): hermes-3 computes the
  zero-current sheath potential phi *before* calling limitFree on Ne/Te
  (i.e. using whatever pre-existing yup/ydown Ne/Te happened to hold from the
  previous call), which this port doesn't replicate -- phi/Ve here use the
  freshly-extrapolated Ne/Te instead. This has no effect on the ion Bohm
  velocity (phi doesn't enter that formula at all), only on the electron
  sheath velocity Ve.
"""

from __future__ import annotations

import jax.numpy as jnp


def limit_free(y_this: jnp.ndarray, y_prev: jnp.ndarray) -> jnp.ndarray:
    """Positivity-preserving one-step extrapolation (limitFree, i=0 level)."""
    scale = jnp.where(
        y_prev < y_this, 1.0, jnp.where(y_prev < 1e-10, 1.0, y_this / y_prev)
    )
    return y_this * scale


def interpolate_sheath_o1(y_this: jnp.ndarray, y_next: jnp.ndarray) -> jnp.ndarray:
    return 0.5 * y_this + 0.5 * y_next


def extrapolate_sheath_o2(y_this: jnp.ndarray, y_prev: jnp.ndarray) -> jnp.ndarray:
    return 1.5 * y_this - 0.5 * y_prev


def extrapolate_grad_o2(y_this: jnp.ndarray, y_next: jnp.ndarray) -> jnp.ndarray:
    return y_this - y_next


def dirichlet_o2(y_this: jnp.ndarray, value: jnp.ndarray) -> jnp.ndarray:
    """The guard (y_next) value making interpolate_sheath_o1 equal `value`."""
    return 2.0 * value - y_this


def ion_bohm_velocity(
    dir: float,
    Ni_this: jnp.ndarray,
    Ni_prev: jnp.ndarray,
    Ti_this: jnp.ndarray,
    Ti_prev: jnp.ndarray,
    Ne_this: jnp.ndarray,
    Ne_next: jnp.ndarray,
    Ni_next: jnp.ndarray,
    Te_this: jnp.ndarray,
    Te_next: jnp.ndarray,
    Z: float,
    A: float,
    adiabatic: float = 5.0 / 3.0,
) -> jnp.ndarray:
    """Ion Bohm sheath velocity, per sheath_boundary_parallel.cxx's ion loop.

    `_this`/`_prev`/`_next` follow the module docstring's convention
    (`_next` is the already-limitFree'd guard value for Ni/Ne/Te). Ti's own
    guard (`limit_free(Ti_this, Ti_prev)`) is computed internally rather than
    taken as an argument, since the caller never needs it for anything else.
    """
    Ni_sh = interpolate_sheath_o1(Ni_this, Ni_next)
    Ne_sh = interpolate_sheath_o1(Ne_this, Ne_next)
    Ti_sh = jnp.maximum(interpolate_sheath_o1(Ti_this, limit_free(Ti_this, Ti_prev)), 1e-5)
    Te_sh = jnp.maximum(interpolate_sheath_o1(Te_this, Te_next), 1e-5)

    s_i = jnp.clip(Ni_sh / jnp.maximum(Ne_sh, 1e-10), 0.0, 1.0)

    grad_ne = extrapolate_grad_o2(Ne_this, Ne_next)
    grad_ni = extrapolate_grad_o2(Ni_this, Ni_next)
    small = jnp.abs(grad_ni) < 1e-3
    grad_ne = jnp.where(small, 1e-3, grad_ne)
    grad_ni = jnp.where(small, 1e-3, grad_ni)

    C_i_sq = jnp.clip((adiabatic * Ti_sh + Z * s_i * Te_sh * grad_ne / grad_ni) / A, 0.0, 100.0)
    return dir * jnp.sqrt(C_i_sq)


def ion_boundary_values(
    dir: float,
    Ni_this: jnp.ndarray,
    Ni_prev: jnp.ndarray,
    Ti_this: jnp.ndarray,
    Ti_prev: jnp.ndarray,
    Pi_this: jnp.ndarray,
    Pi_prev: jnp.ndarray,
    Vi_this: jnp.ndarray,
    Ne_this: jnp.ndarray,
    Ne_prev: jnp.ndarray,
    Te_this: jnp.ndarray,
    Te_prev: jnp.ndarray,
    Z: float,
    A: float,
    adiabatic: float = 5.0 / 3.0,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """The three guard ("_next") values sheath_boundary_parallel.cxx's main
    ion loop actually writes back into the state (``setBoundary`` on
    density/pressure/velocity) -- i.e. what ``evolve_momentum``'s
    Div_par_fvv/Grad_par should use as ``f_up``/``f_down`` at a boundary
    point instead of the (invalid, field-line-left-the-domain) FCI
    interpolation. Density/pressure get the plain positivity-preserving
    ``limitFree`` continuation; velocity gets the actual Bohm-sheath
    condition via ``dirichlet_o2``. Returns ``(Ni_next, Pi_next, Vi_next)``.
    """
    Ni_next = limit_free(Ni_this, Ni_prev)
    Pi_next = limit_free(Pi_this, Pi_prev)
    Ne_next = limit_free(Ne_this, Ne_prev)
    Te_next = limit_free(Te_this, Te_prev)

    V_sheath = ion_bohm_velocity(
        dir, Ni_this, Ni_prev, Ti_this, Ti_prev,
        Ne_this, Ne_next, Ni_next, Te_this, Te_next, Z, A, adiabatic,
    )
    Vi_next = dirichlet_o2(Vi_this, V_sheath)
    return Ni_next, Pi_next, Vi_next


def electron_velocity(
    dir: float,
    Te_this: jnp.ndarray,
    Te_next: jnp.ndarray,
    phi_this: jnp.ndarray,
    phi_next: jnp.ndarray,
    Me: float,
    Ge: float = 0.0,
    wall_potential: jnp.ndarray | float = 0.0,
    floor_potential: bool = True,
) -> jnp.ndarray:
    """Electron sheath velocity, per sheath_boundary_parallel.cxx's electron block."""
    Te_sh = jnp.maximum(interpolate_sheath_o1(Te_this, Te_next), 1e-10)
    phi_sh = interpolate_sheath_o1(phi_this, phi_next)
    if floor_potential:
        phi_sh = jnp.maximum(phi_sh, wall_potential)
    return jnp.where(
        Te_sh < 1e-10,
        0.0,
        dir * jnp.sqrt(Te_sh / (2 * jnp.pi * Me)) * (1.0 - Ge) * jnp.exp(-(phi_sh - wall_potential) / Te_sh),
    )


def zero_current_phi(
    ion_sum: jnp.ndarray, Te_this: jnp.ndarray, Me: float, Ge: float = 0.0
) -> jnp.ndarray:
    """Zero-current sheath potential (Tskhakaya 2005, eq. 22 with I=0).
    `ion_sum` = sum over charged ion species of s_i * Z_i * sin_alpha * C_i.
    """
    return jnp.where(
        Te_this <= 0.0,
        0.0,
        Te_this * jnp.log(jnp.sqrt(Te_this / (Me * 2 * jnp.pi)) * (1.0 - Ge) / ion_sum),
    )
