"""Parallel momentum equation, ported from hermes-3's evolve_momentum.cxx --
group-2 scope: no ExB/phi terms (needs vorticity, not ported yet), no
electromagnetic (Apar) terms, no hyper-diffusion/low-density diffusion (all
off by default in the C++ source too).

Confirmed from evolve_momentum.cxx: when ``state["fields"]["phi"]`` isn't
set, the entire ExB/parallel-electric-field block reduces to
``ddt(NV) = 0.0`` (the else branch), leaving exactly:

    ddt(NV) = -AA * Div_par_fvv(Nlim, V, wave_speed) - Grad_par(P)
              + momentum_source + NV_err

``NV_err`` is the correction for the density floor: V is computed as
``NV / (AA * Nlim)`` (Nlim = max(N, density_floor)) but NV is then
recalculated as ``AA * N * V`` using the *unfloored* N -- these only differ
where N < density_floor, i.e. essentially never in practice, but it's cheap
to include exactly.
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_rf.fci.transform import FCITransform, ydown, yup
from bsting_rf.grid.geometry import Geometry
from bsting_rf.operators.parallel import div_par_fvv, grad_par


def evolve_momentum(
    N: jnp.ndarray,
    NV: jnp.ndarray,
    P: jnp.ndarray,
    AA: float,
    geometry: Geometry,
    transform: FCITransform,
    wave_speed: jnp.ndarray | None = None,
    momentum_source: jnp.ndarray | float = 0.0,
    density_floor: float = 1e-5,
) -> jnp.ndarray:
    """ddt(NV) for a single species, no ExB/electromagnetic terms."""
    Nlim = jnp.maximum(N, density_floor)
    V = NV / (AA * Nlim)
    NV_err = NV * (N / Nlim - 1.0)  # zero wherever N >= density_floor

    if wave_speed is None:
        wave_speed = jnp.zeros_like(N)

    Nlim_up, Nlim_down = yup(Nlim, transform), ydown(Nlim, transform)
    V_up, V_down = yup(V, transform), ydown(V, transform)
    P_up, P_down = yup(P, transform), ydown(P, transform)

    Bxy_up, Bxy_down = yup(geometry.Bxy, transform), ydown(geometry.Bxy, transform)

    advection = div_par_fvv(
        Nlim, Nlim_up, Nlim_down, V, V_up, V_down, wave_speed,
        geometry.Bxy, Bxy_up, Bxy_down, geometry.dy, geometry.g_22,
    )
    pressure_force = grad_par(P_up, P_down, geometry.dy, geometry.g_22)

    return -AA * advection - pressure_force + momentum_source + NV_err
