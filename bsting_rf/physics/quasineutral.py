"""Quasineutrality electron-density closure, ported from hermes-3's
quasineutral.cxx. Purely algebraic (Component::transform, not finally/ddt)
-- no operators, no y-derivatives, just enforcing charge neutrality
point-by-point:

    N_this = floor(sum_{other species} (Z_i * N_i) / (-charge_this), 0)

The summation over other species is left to the caller (plain Python, not
physics worth wrapping) -- this function takes the already-summed
``charge_density_other`` directly.
"""

from __future__ import annotations

import jax.numpy as jnp


def quasineutral_density(charge_density_other: jnp.ndarray, charge: float) -> jnp.ndarray:
    """Density of a species whose own density is set by quasineutrality
    against all other (charged) species -- e.g. electrons, with
    ``charge_density_other = sum(Z_i * N_i)`` over ion species."""
    return jnp.maximum(charge_density_other / (-charge), 0.0)
