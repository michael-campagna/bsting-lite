"""Density continuity equation, ported from hermes-3's evolve_density.cxx --
Group-1 minimal scope: fixed/prescribed parallel velocity (no self-consistent
momentum equation yet), no ExB advection (needs vorticity/phi, not ported
yet), no low-density diffusion/hyper-diffusion (all off by default in the
C++ source too).

Confirmed from evolve_density.cxx::finally(): when a parallel velocity is
set and no ExB/phi terms are active, the whole RHS reduces to exactly:

    ddt(N) = -Div_par_mod(N, V, fastest_wave, flow_ylow, fixflux=false,
                          dissipative) + Sn

where Sn is the density source (species["density_source"]). This is a
direct, minimal transcription of that reduced case -- see
operators/finite_volume.py for Div_par_mod itself.
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_rf.fci.transform import FCITransform
from bsting_rf.operators.finite_volume import FVGeometry, div_par_mod


def evolve_density(
    N: jnp.ndarray,
    V: jnp.ndarray,
    source: jnp.ndarray,
    transform: FCITransform,
    fv_geometry: FVGeometry,
    wave_speed: jnp.ndarray | None = None,
    dissipative: bool = False,
) -> jnp.ndarray:
    """ddt(N) for a single species with a prescribed parallel velocity V."""
    if wave_speed is None:
        wave_speed = jnp.zeros_like(N)
    advection, _flow_ylow = div_par_mod(
        N, V, wave_speed, transform, fv_geometry, dissipative=dissipative, bndry_flux=True
    )
    return -advection + source
