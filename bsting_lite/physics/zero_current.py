"""Zero-current electron-velocity closure, ported from hermes-3's
zero_current.cxx. Purely algebraic (Component::transform, not finally/ddt)
-- no operators, no y-derivatives: derives this species' velocity from the
requirement that total electric current is zero,

    V_this = sum_{other species} (Z_i * N_i * V_i) / (-charge_this * N_this)

The summation over other species is left to the caller (plain Python) --
this function takes the already-summed ``current_other`` directly.
"""

from __future__ import annotations

import jax.numpy as jnp


def zero_current_velocity(
    current_other: jnp.ndarray,
    N: jnp.ndarray,
    charge: float,
    density_floor: float = 1e-5,
) -> jnp.ndarray:
    """Velocity of a species whose own velocity is set by requiring zero net
    current -- e.g. electrons, with ``current_other = sum(Z_i * N_i * V_i)``
    over ion species carrying a current."""
    # jnp.abs(N): see physics/rhs.py::_build_working_species's own docstring.
    return current_other / (-charge * jnp.maximum(jnp.abs(N), density_floor))
