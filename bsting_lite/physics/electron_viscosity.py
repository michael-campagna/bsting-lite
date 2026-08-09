"""Braginskii parallel electron viscosity, ported from hermes-3's
electron_viscosity.cxx -- parallel-only scope (the flux limiter
``eta_limit_alpha``, default off in the real C++, is not ported; every
real FCI/stellarator example leaves it at its default anyway).

    eta = (4/3) * 0.73 * P * tau,  tau = 1 / collision_frequency
    viscosity = sqrt(Bxy) * Div_par_K_Grad_par_mod(eta / Bxy, sqrt(Bxy) * V)
    momentum_source += viscosity

Not used by any real FCI/stellarator example in hermes-3 (confirmed by
grepping every ``examples/{fci,stellarator}/*/BOUT.inp``) -- ported anyway
per the project's "include all the same physics" scope. Needs
``collision_frequency`` (``physics/rhs.py::_apply_collisions``, which must
run first -- matches ``electron_viscosity.hxx``'s own doc: "Needs to be
calculated after collisions").
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_lite.fci.transform import FCITransform, yup, ydown
from bsting_lite.grid.geometry import Geometry
from bsting_lite.operators.finite_volume import FVGeometry, div_par_k_grad_par_mod
from bsting_lite.physics.boundary_x import XBoundaryCondition, apply_x_boundary

_NEUMANN_0 = XBoundaryCondition("neumann", 0.0)


def electron_viscosity(
    P: jnp.ndarray,
    V: jnp.ndarray,
    collision_frequency: jnp.ndarray,
    geometry: Geometry,
    transform: FCITransform,
    fv_geometry: FVGeometry,
) -> jnp.ndarray:
    """Momentum-source contribution from parallel electron viscosity."""
    tau = 1.0 / collision_frequency
    eta = (4.0 / 3.0) * 0.73 * P * tau
    # electron_viscosity.cxx applies `eta.applyBoundary("neumann")` directly
    # to eta's own x guard cells (unconditionally, not gated on isFci()) --
    # see the matching fix/comment in ion_viscosity.py.
    if geometry.mxg == 2:
        eta = apply_x_boundary(eta, geometry.dx, geometry.mxg, _NEUMANN_0, _NEUMANN_0)

    Bxy = geometry.Bxy
    sqrtB = jnp.sqrt(Bxy)

    # See ion_viscosity.py's matching comment: k=eta/Bxy and f=sqrtB*V must
    # not be interpolated as combined fields -- BOUT-dev's Field3D
    # operator/ and operator* propagate parallel slices as
    # (a/b).yup() = a.yup()/b.yup(), not interp(a/b).
    Bxy_up = yup(Bxy, transform)
    Bxy_up = jnp.where(jnp.abs(Bxy_up) < 1e-3, Bxy, Bxy_up)
    Bxy_down = ydown(Bxy, transform)
    Bxy_down = jnp.where(jnp.abs(Bxy_down) < 1e-3, Bxy, Bxy_down)

    eta_up, eta_down = yup(eta, transform), ydown(eta, transform)
    k_up, k_down = eta_up / Bxy_up, eta_down / Bxy_down

    sqrtB_up, sqrtB_down = jnp.sqrt(Bxy_up), jnp.sqrt(Bxy_down)
    V_up, V_down = yup(V, transform), ydown(V, transform)
    f_up, f_down = sqrtB_up * V_up, sqrtB_down * V_down

    conduction, _ = div_par_k_grad_par_mod(
        eta / Bxy, sqrtB * V, geometry.dy, transform, fv_geometry,
        k_up=k_up, k_down=k_down, f_up=f_up, f_down=f_down,
    )
    return sqrtB * conduction
