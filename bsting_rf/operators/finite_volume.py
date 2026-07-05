"""Finite-volume parallel advection, ported from hermes-3's own
``include/div_ops.hxx::Div_par_mod`` (NOT BOUT-dev's ``FV::Div_par``/
``Div_par_mod`` -- hermes-3 defines its own version). This is the operator
actually used by nearly every ``evolve_*`` component (density, momentum,
pressure, energy, neutrals, ...) for parallel advection, so it matters more
than the plain ``operators.parallel.div_par`` ported earlier.

Confirmed from source: ``Div_par_mod``'s generic (non-FCI) branch runs a
flux-limited upwind/Lax-Friedrichs scheme (the ``MC`` slope limiter, wave-
speed blending) -- but its **FCI branch is a separate, much simpler code
path** (``div_ops.hxx`` lines ~587-655) that never applies any slope limiter
at all. For the default ``dissipative=false`` case it's just a symmetric
midpoint-average flux; ``dissipative=true`` adds Lax-Friedrichs-style
upwind dissipation using a local max wave speed, reverting to the midpoint
average at domain boundaries. So despite the class name and the non-FCI
branch's complexity, no limiter porting is needed for bsting_rf's FCI-only
scope.

The needed cell-face-area/volume geometry (``cellvolume``, ``cellarea_yup``,
``cellarea_ydown``) is hermes-3-specific setup, not BOUT-dev core -- traced
to ``hermes-3.cxx``'s FCI normalization block:
    J_perp = sqrt(g_11 * g_33 - g_13^2)                     (grid/geometry.py)
    By_cell_yhigh = 0.5 * (Bxy + Bxy.yup())
    By_cell_ylow  = 0.5 * (Bxy + Bxy.ydown())
    cellarea_yup   = J_perp * dx * dz * Bxy / By_cell_yhigh
    cellarea_ydown = J_perp * dx * dz * Bxy / By_cell_ylow
    cellvolume     = J * dx * dy * dz
``has_bndry_yup``/``has_bndry_ydown`` (points where the field line leaves the
domain, or there's no y+-1 plane at all) are exactly
``fci.transform.FCIMap.is_boundary`` for the forward/backward maps
respectively -- confirmed against hermes-3.cxx's own construction, which
iterates the same parallel-boundary-region points FCITransform builds.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from bsting_rf.fci.transform import FCITransform, ydown, yup
from bsting_rf.grid.geometry import Geometry


@dataclass(frozen=True)
class FVGeometry:
    cellvolume: jnp.ndarray
    cellarea_yup: jnp.ndarray
    cellarea_ydown: jnp.ndarray
    has_bndry_yup: jnp.ndarray
    has_bndry_ydown: jnp.ndarray


def build_fv_geometry(geometry: Geometry, transform: FCITransform) -> FVGeometry:
    Bxy = geometry.Bxy

    Bxy_up = yup(Bxy, transform)
    Bxy_up = jnp.where(jnp.abs(Bxy_up) < 1e-3, Bxy, Bxy_up)
    Bxy_down = ydown(Bxy, transform)
    Bxy_down = jnp.where(jnp.abs(Bxy_down) < 1e-3, Bxy, Bxy_down)

    by_cell_yhigh = 0.5 * (Bxy + Bxy_up)
    by_cell_ylow = 0.5 * (Bxy + Bxy_down)

    cellarea_yup = geometry.J_perp * geometry.dx * geometry.dz * Bxy / by_cell_yhigh
    cellarea_ydown = geometry.J_perp * geometry.dx * geometry.dz * Bxy / by_cell_ylow
    cellvolume = geometry.J * geometry.dx * geometry.dy * geometry.dz

    return FVGeometry(
        cellvolume=cellvolume,
        cellarea_yup=cellarea_yup,
        cellarea_ydown=cellarea_ydown,
        has_bndry_yup=transform.forward.is_boundary,
        has_bndry_ydown=transform.backward.is_boundary,
    )


def div_par_mod(
    f: jnp.ndarray,
    v: jnp.ndarray,
    wave_speed: jnp.ndarray,
    transform: FCITransform,
    fv_geometry: FVGeometry,
    dissipative: bool = False,
    bndry_flux: bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Finite-volume parallel divergence of v*f. Returns (ddt contribution,
    flow_ylow diagnostic), matching Div_par_mod's (return value, out-param).
    """
    f_up, f_down = yup(f, transform), ydown(f, transform)
    v_up, v_down = yup(v, transform), ydown(v, transform)

    cellarea_yup = fv_geometry.cellarea_yup
    cellarea_ydown = fv_geometry.cellarea_ydown
    has_bndry_yup = fv_geometry.has_bndry_yup
    has_bndry_ydown = fv_geometry.has_bndry_ydown

    flux_up_midpoint = 0.25 * (f + f_up) * (v + v_up) * cellarea_yup
    flux_down_midpoint = 0.25 * (f + f_down) * (v + v_down) * cellarea_ydown

    if dissipative:
        amax = jnp.maximum(jnp.maximum(wave_speed, jnp.abs(v)), jnp.maximum(jnp.abs(v_up), jnp.abs(v_down)))
        flux_up = 0.5 * (f * (v + amax) + f_up * (v_up - amax)) * cellarea_yup
        flux_down = 0.5 * (f * (v - amax) + f_down * (v_down + amax)) * cellarea_ydown
        flux_up = jnp.where(has_bndry_yup, flux_up_midpoint, flux_up)
        flux_down = jnp.where(has_bndry_ydown, flux_down_midpoint, flux_down)
    else:
        flux_up = flux_up_midpoint
        flux_down = flux_down_midpoint

    if not bndry_flux:
        flux_up = jnp.where(has_bndry_yup, 0.0, flux_up)
        flux_down = jnp.where(has_bndry_ydown, 0.0, flux_down)

    flow_ylow = jnp.where(
        has_bndry_yup,
        flux_up / fv_geometry.cellvolume,
        jnp.where(has_bndry_ydown, flux_down / fv_geometry.cellvolume, 0.0),
    )

    result = (flux_up - flux_down) / fv_geometry.cellvolume
    return result, flow_ylow
