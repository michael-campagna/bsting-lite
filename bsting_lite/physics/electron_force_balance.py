"""Electron force-balance closure, ported from hermes-3's
electron_force_balance.cxx. An alternative to quasineutral+zero_current
(mutually exclusive with a solved electrostatic potential -- the C++ throws
if ``state["fields"]["phi"]`` is set): rather than deriving Ne/Ve
algebraically, this assumes Ne evolves normally (its own evolve_density) and
instead balances the electron parallel pressure gradient against the
parallel electric field,

    Epar = (-Grad_par(Pe) + momentum_source_e) / floor(Ne, density_floor)

then applies the resulting force to every other charged species:

    momentum_source_i += Z_i * N_i * Epar

Uses the already-ported ``operators/parallel.py::grad_par`` -- no new
operator needed.
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_lite.operators.parallel import grad_par


def electron_force_balance_epar(
    Pe_up: jnp.ndarray,
    Pe_down: jnp.ndarray,
    dy: jnp.ndarray,
    g_22: jnp.ndarray,
    Ne: jnp.ndarray,
    momentum_source_e: jnp.ndarray | float = 0.0,
    density_floor: float = 1e-5,
) -> jnp.ndarray:
    """Parallel electric field implied by electron force balance."""
    force_density = -grad_par(Pe_up, Pe_down, dy, g_22) + momentum_source_e
    return force_density / jnp.maximum(Ne, density_floor)


def electron_force_balance_ion_force(Epar: jnp.ndarray, N: jnp.ndarray, charge: float) -> jnp.ndarray:
    """Force this field applies to another (ion) species with density N,
    charge -- add to that species' momentum_source."""
    return charge * N * Epar
