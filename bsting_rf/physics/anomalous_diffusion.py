"""Anomalous cross-field transport, ported from hermes-3's
anomalous_diffusion.cxx -- the simpler, 2D z-averaged, tokamak-style
alternative to ``physics/anomalous_diffusion_3d.py``/
``anomalous_diffusion_3d.cxx``, which every real FCI example in this
project's reference set actually uses instead. Kept since it's a real,
distinct hermes-3 component, but NOT validated against a real hermes-3 run
(no reference FCI example exercises it) -- treat as ported-but-unverified,
unlike everything else in this codebase. Adds density/momentum/energy
source terms driven by user-specified diffusion coefficients (D, chi, nu --
typically flux-functions, not self-consistent turbulence):

    density_source  += Div_perp(D * Grad_perp(N))
    momentum_source += Div_perp(AA * V * D * Grad_perp(N)) + Div_perp(nu * AA * N * Grad_perp(V))
    energy_source    += Div_perp((3/2) * T * D * Grad_perp(N)) + Div_perp(chi * N * Grad_perp(T))

Confirmed from source (``N2D = DC(N)`` etc.): N/T/V are z-averaged before
differencing. This module z-averages then broadcasts back to a full 3D
(x, y, z) array (matching BOUT++'s Field2D->Field3D promotion) rather than
working in 2D directly, since ``operators/perpendicular.py::
div_a_grad_perp_upwind_x`` needs the real (possibly z-varying) metric at
each z-plane -- see that module's docstring.

Not ported: ``anomalous_sheath_flux`` (the C++ default, false, zeroes the Y
boundary via a Neumann condition on the z-averaged profiles before
differencing -- since the Y-flux is already identically zero here, per the
operator's docstring, this boundary condition has no effect on the X-flux
result and is a no-op for bsting_rf; kept out rather than ported as dead
code).
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_rf.grid.geometry import Geometry
from bsting_rf.operators.perpendicular import div_a_grad_perp_upwind_x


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
