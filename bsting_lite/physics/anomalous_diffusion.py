"""Anomalous cross-field transport, ported from hermes-3's
anomalous_diffusion.cxx -- the simpler, 2D z-averaged, tokamak-style
alternative to ``physics/anomalous_diffusion_3d.py``/
``anomalous_diffusion_3d.cxx``, which every real FCI example in this
project's reference set actually uses instead. Adds density/momentum/
energy source terms driven by user-specified diffusion coefficients (D,
chi, nu -- typically flux-functions, not self-consistent turbulence):

    density_source  += Div_perp(D * Grad_perp(N))
    momentum_source += Div_perp(AA * V * D * Grad_perp(N)) + Div_perp(nu * AA * N * Grad_perp(V))
    energy_source    += Div_perp((3/2) * T * D * Grad_perp(N)) + Div_perp(chi * N * Grad_perp(T))

Confirmed from source (``N2D = DC(N)`` etc.): N/T/V are z-averaged before
differencing. This module z-averages then broadcasts back to a full 3D
(x, y, z) array (matching BOUT++'s Field2D->Field3D promotion) rather than
working in 2D directly, since ``operators/perpendicular.py::
div_a_grad_perp_upwind_x`` needs the real (possibly z-varying) metric at
each z-plane -- see that module's docstring.

**Cannot be validated against real hermes-3 on any grid this project can
build (confirmed 2026-07-13, task #119, not merely assumed).** Real
hermes-3's own ``AnomalousDiffusion::transform()`` is structurally
incompatible with the FCI paralleltransform every grid in this project
uses, at two independent points, both hit directly:
  1. Its default (``anomalous_sheath_flux=false``) Y-boundary handling
     calls ``mesh->iterateBndryLowerY()``/``iterateBndryUpperY()``, which
     throws ``"FCI should never use this iterator"`` on any FCI mesh.
  2. Even with ``anomalous_sheath_flux=true`` (skipping the above), the
     component's own operator (``Div_a_Grad_perp_upwind_flows``, hermes-3's
     ``div_ops.cxx``) asserts ``f.hasParallelSlices()`` -- which FCI fields
     never satisfy, since FCI computes yup/ydown via its own Hermite-spline
     machinery (``FCIMap``), not the standard mesh communication this
     assertion checks for.
This is the same class of finding as ``classical_diffusion.cxx``
(PARITY.md's Transport table) -- a real hermes-3 component that simply
cannot run under FCI, regardless of grid curvature or flatness, so there
is no reference to validate this port against in this project's scope.
The port itself is kept (it's correct, self-contained code, matching the
C++ formula exactly -- see the formulas above) and selectable via
``SpeciesConfig.anomalous_diffusion_z_averaged``, but its status is
"ported, cannot be validated here" rather than "validated" -- do not
treat it as verified the way every other ✅ component in this codebase is.

Not ported: ``anomalous_sheath_flux`` itself as a behavioral option (the
C++ default, false, zeroes the Y boundary via a Neumann condition on the
z-averaged profiles before differencing -- since the Y-flux is already
identically zero here regardless, per the operator's docstring, this
setting has no effect on bsting_lite's own X-flux result either way; kept
out rather than ported as dead code).
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_lite.grid.geometry import Geometry
from bsting_lite.operators.perpendicular import div_a_grad_perp_upwind_x


def _z_averaged_3d(f: jnp.ndarray) -> jnp.ndarray:
    """z-average then broadcast back to the original (x, y, z) shape."""
    return jnp.broadcast_to(jnp.mean(f, axis=-1, keepdims=True), f.shape)


def anomalous_diffusion(
    N: jnp.ndarray,
    AA: float,
    geometry: Geometry,
    T: jnp.ndarray | None = None,
    V: jnp.ndarray | None = None,
    D: jnp.ndarray | float | None = None,
    chi: jnp.ndarray | float | None = None,
    nu: jnp.ndarray | float | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Returns (density_source, momentum_source, energy_source) as 3D
    (x, y, z) arrays (z-degenerate, per the module docstring)."""
    g11, J, dx = geometry.g11, geometry.J, geometry.dx

    N3D = _z_averaged_3d(N)
    T3D = _z_averaged_3d(T) if T is not None else jnp.zeros_like(N3D)
    V3D = _z_averaged_3d(V) if V is not None else jnp.zeros_like(N3D)

    density_source = jnp.zeros_like(N3D)
    momentum_source = jnp.zeros_like(N3D)
    energy_source = jnp.zeros_like(N3D)

    if D is not None:
        density_source += div_a_grad_perp_upwind_x(D * jnp.ones_like(N3D), N3D, g11, J, dx)
        momentum_source += div_a_grad_perp_upwind_x(AA * V3D * D, N3D, g11, J, dx)
        energy_source += div_a_grad_perp_upwind_x(1.5 * T3D * D, N3D, g11, J, dx)

    if chi is not None:
        energy_source += div_a_grad_perp_upwind_x(chi * N3D, T3D, g11, J, dx)

    if nu is not None:
        momentum_source += div_a_grad_perp_upwind_x(nu * AA * N3D, V3D, g11, J, dx)

    return density_source, momentum_source, energy_source
