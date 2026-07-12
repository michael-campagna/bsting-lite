"""Anomalous cross-field transport, ported from hermes-3's
anomalous_diffusion_3d.cxx -- the 3D-FCI-aware component every real FCI
example actually uses (confirmed: tests/integrated/2D-density-anomalous-fci
uses ``type = evolve_density, anomalous_diffusion_3d``, not the plain
``anomalous_diffusion`` -- see physics/anomalous_diffusion.py, the simpler
z-averaged tokamak-style alternative, kept but not validated against a real
run since nothing in this project's reference examples uses it).

    density_source  += Div_perp(D * Grad_perp(N))
    momentum_source += Div_perp(AA * V * D * Grad_perp(N)) + Div_perp(nu * AA * N * Grad_perp(V))
    energy_source    += Div_perp((3/2) * T * D * Grad_perp(N)) + Div_perp(chi * N * Grad_perp(T))

using ``operators/perpendicular.py::div_a_grad_perp_fv`` -- confirmed from
source, ``upwind=True`` only for the D-driven momentum term (hardcoded
``true`` in the C++ call, unlike every other term here, which passes the
local ``upwind`` variable that's never reassigned from its initial
``false``) -- the C++ comment ("upwind operators used, or unphysical
increases in temperature and flow can be produced") notwithstanding, only
that one term actually gets it.

Not ported: ``use_finite_difference`` (an alternate, non-finite-volume
``Div_a_Grad_perp_curv`` path, off by default), ``anomalous_D_par``
(parallel anomalous diffusion, off by default), ``tracedensity`` (a
diagnostic-tracer-species feature unrelated to the main transport
equations), ``anomalous_sheath_flux`` (off by default; would need real
sheath-adjacent handling to port meaningfully).
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_rf.grid.geometry import Geometry
from bsting_rf.operators.perpendicular import div_a_grad_perp_fv


def anomalous_diffusion_3d(
    N: jnp.ndarray,
    AA: float,
    dagp_fv_factors: dict[str, jnp.ndarray],
    mxg: int,
    T: jnp.ndarray | None = None,
    V: jnp.ndarray | None = None,
    D: jnp.ndarray | float | None = None,
    chi: jnp.ndarray | float | None = None,
    nu: jnp.ndarray | float | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Returns (density_source, momentum_source, energy_source) as 3D
    (x, y, z) arrays. ``dagp_fv_factors`` -- from
    ``operators/perpendicular.py::resolve_dagp_fv_factors`` -- carries the
    (y-plane-local) XX/XZ/ZX/ZZ/volume factors ``div_a_grad_perp_fv``
    needs.

    ``div_a_grad_perp_fv``'s own outermost-guard-row geometric factors
    (``volume`` in particular) are exactly zero, so its output is
    structurally NaN/Inf at those two rows on either x boundary regardless
    of the input -- the same issue found and fixed for
    ``physics/relax_potential.py::relax_potential_ddt_phi1`` (task #71),
    but not previously applied here. Confirmed directly (task #82): with
    this unmasked, a production-grid run with nonzero anomalous
    coefficients poisons the density/momentum/energy sources with NaN/Inf
    from the very first ``rhs()`` call -- diffrax then rejects every step
    chasing an undefined error norm, which looks exactly like a solver
    hang but has nothing to do with the Laplacian solve method or Newton's
    iteration budget. All three returned sources are masked to 0 at the
    same guard rows (same ``jnp.where(boundary_rows, 0.0, ...)``
    convention used throughout this project).
    """
    fac_XX, fac_XZ = dagp_fv_factors["XX"], dagp_fv_factors["XZ"]
    fac_ZX, fac_ZZ = dagp_fv_factors["ZX"], dagp_fv_factors["ZZ"]
    volume = dagp_fv_factors["volume"]

    T = T if T is not None else jnp.zeros_like(N)
    V = V if V is not None else jnp.zeros_like(N)

    def dagp(a, f, upwind):
        return div_a_grad_perp_fv(a, f, fac_XX, fac_XZ, fac_ZX, fac_ZZ, volume, upwind=upwind)

    density_source = jnp.zeros_like(N)
    momentum_source = jnp.zeros_like(N)
    energy_source = jnp.zeros_like(N)

    if D is not None:
        density_source = density_source + dagp(D * jnp.ones_like(N), N, upwind=False)
        momentum_source = momentum_source + dagp(AA * V * D, N, upwind=True)
        energy_source = energy_source + dagp(1.5 * T * D, N, upwind=False)

    if chi is not None:
        energy_source = energy_source + dagp(chi * N, T, upwind=False)

    if nu is not None:
        momentum_source = momentum_source + dagp(nu * AA * N, V, upwind=False)

    nx = N.shape[0]
    ix = jnp.arange(nx)[:, None, None]
    boundary_rows = (ix == mxg - 1) | (ix == mxg - 2) | (ix == nx - mxg) | (ix == nx - mxg + 1)
    density_source = jnp.where(boundary_rows, 0.0, density_source)
    momentum_source = jnp.where(boundary_rows, 0.0, momentum_source)
    energy_source = jnp.where(boundary_rows, 0.0, energy_source)

    return density_source, momentum_source, energy_source
