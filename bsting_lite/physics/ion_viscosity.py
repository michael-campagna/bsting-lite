"""Braginskii parallel ion viscosity, ported from hermes-3's
ion_viscosity.cxx -- parallel-only scope (``perpendicular=false``, the real
C++ default): the perpendicular stress-tensor piece needs a curvature
vector (``bxcv``, a tokamak-equilibrium-grid field not provided by any real
FCI/stellarator grid) and a self-consistent ``phi``/``DivJextra`` coupling
into vorticity, and z-averages (``DC()``) quantities that don't make sense
for a genuinely 3D stellarator field -- not ported. The flux limiter
(``eta_limit_alpha``, default off) is also not ported, matching every real
FCI/stellarator example's own defaults.

    eta = 1.28 * P * tau,  tau = 1 / collision_frequency
    div_Pi_cipar = sqrt(Bxy) * Div_par_K_Grad_par_mod(eta / Bxy, sqrt(Bxy) * V)
    momentum_source += div_Pi_cipar
    energy_source -= V * div_Pi_cipar   (if heating, the real default)

Applies to every charged, non-electron species. Not used by any real
FCI/stellarator example in hermes-3 (confirmed by grepping every
``examples/{fci,stellarator}/*/BOUT.inp``) -- ported anyway per the
project's "include all the same physics" scope. Needs
``collision_frequency`` (``physics/rhs.py::_apply_collisions``, which must
run first -- matches ``ion_viscosity.hxx``'s own doc: "Needs to be
calculated after collisions").
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_lite.fci.transform import FCITransform, yup, ydown
from bsting_lite.grid.geometry import Geometry
from bsting_lite.operators.finite_volume import FVGeometry, div_par_k_grad_par_mod
from bsting_lite.physics.boundary_x import XBoundaryCondition, apply_x_boundary

_NEUMANN_0 = XBoundaryCondition("neumann", 0.0)


def ion_viscosity(
    P: jnp.ndarray,
    V: jnp.ndarray,
    collision_frequency: jnp.ndarray,
    geometry: Geometry,
    transform: FCITransform,
    fv_geometry: FVGeometry,
    heating: bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Returns (momentum_source contribution, energy_source contribution)
    from parallel ion viscosity for one charged species."""
    tau = 1.0 / collision_frequency
    eta = 1.28 * P * tau
    # ion_viscosity.cxx applies `eta.applyBoundary("neumann")` directly to
    # eta's own x guard cells -- found 2026-07-06, the same bug class as the
    # Bxy fix in grid/geometry.py: eta's guard cells must NOT be left as the
    # naive product of P's and tau's own (already boundary-consistent)
    # guard cells, since neumann(P*tau) != neumann(P)*neumann(tau) in
    # general (linear extrapolation doesn't distribute over a product).
    if geometry.mxg == 2:
        eta = apply_x_boundary(eta, geometry.dx, geometry.mxg, _NEUMANN_0, _NEUMANN_0)

    Bxy = geometry.Bxy
    sqrtB = jnp.sqrt(Bxy)

    # k = eta/Bxy and f = sqrtB*V must NOT be interpolated as combined
    # fields -- found 2026-07-06 via direct hermes-3 instrumentation:
    # BOUT-dev's Field3D operator/ and operator* propagate parallel slices
    # as (a/b).yup() = a.yup()/b.yup() (and likewise for *), i.e. dividing/
    # multiplying the *separately interpolated* factors, not interpolating
    # the combined quotient/product. FCI interpolation doesn't commute
    # with division/multiplication on a curved grid, so `yup(eta/Bxy)`
    # (this function's naive default) differs measurably from
    # `yup(eta)/yup(Bxy)` (what hermes-3 actually computes) -- see
    # operators/finite_volume.py::div_par_k_grad_par_mod's docstring for
    # the full derivation. Bxy's own yup()/ydown() use the same <1e-3
    # fallback as operators/finite_volume.py::build_fv_geometry, since
    # that's the actual coord->Bxy.yup()/ydown() hermes-3 uses everywhere.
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
    div_pi_cipar = sqrtB * conduction

    energy_source = -V * div_pi_cipar if heating else jnp.zeros_like(div_pi_cipar)
    return div_pi_cipar, energy_source
