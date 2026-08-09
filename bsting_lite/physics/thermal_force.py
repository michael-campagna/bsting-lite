"""Braginskii-type parallel thermal force, ported from hermes-3's
``thermal_force.cxx``.

Per its own header docstring, this is "a quite crude approximation ...
intended for initial development and testing", valid only for trace heavy
ions in a light main-ion species -- not used by any real FCI/stellarator
example in hermes-3 (confirmed by grepping every ``examples/{fci,
stellarator}/*/BOUT.inp``), ported anyway per the project's "include all
the same physics" scope. Two independent pieces, both algebraic given an
already-computed ``Grad_par``:

- **electron-ion** (``electron_ion=true``, the default): a force
  ``0.71 * Z^2 * n_i * Grad_par(Te)`` on every charged, non-electron
  species, with the opposite reaction on the electrons' own
  momentum_source (Stangeby's parallel electron thermal force,
  ``0.71 Z^2 n grad(Te)``).
- **ion-ion** (``ion_ion=true``, the default): for every pair of charged,
  non-electron species where one has ``AA < 4`` ("light") and the other
  ``AA > 10`` ("heavy") -- combinations that don't fit this pattern are
  silently skipped, matching ``thermal_force.cxx``'s own behaviour (it only
  logs a one-time warning, doesn't error) -- a force
  ``beta * n_heavy * Grad_par(T_light)`` on the heavy species, with the
  opposite reaction on the light species. ``beta`` is Stangeby (p298)'s
  ion-ion thermal force coefficient, a function of the heavy/light mass
  ratio ``mu = AA_heavy / (AA_light + AA_heavy)`` and the heavy species'
  charge.
"""

from __future__ import annotations

import jax.numpy as jnp


def electron_ion_thermal_force(N_ion: jnp.ndarray, Z_ion: float, grad_Te: jnp.ndarray) -> jnp.ndarray:
    """Force on a charged species from electron-ion collisions -- add this
    to that species' momentum_source, and subtract it from the electrons'."""
    return N_ion * (0.71 * Z_ion**2) * grad_Te


def ion_ion_thermal_force_beta(mu: float, Z_heavy: float) -> float:
    """Stangeby (p298)'s ion-ion thermal force coefficient."""
    return (
        3.0
        * (mu + 5.0 * jnp.sqrt(2.0) * Z_heavy**2 * (1.1 * mu**2.5 - 0.35 * mu**1.5) - 1.0)
        / (2.6 - 2.0 * mu + 5.4 * mu**2)
    )


def ion_ion_thermal_force(
    N_heavy: jnp.ndarray,
    AA_light: float,
    AA_heavy: float,
    Z_heavy: float,
    grad_Ti_light: jnp.ndarray,
) -> jnp.ndarray:
    """Force on the heavy (trace) species from light-ion collisions -- add
    this to the heavy species' momentum_source, and subtract it from the
    light species'."""
    mu = AA_heavy / (AA_light + AA_heavy)
    beta = ion_ion_thermal_force_beta(mu, Z_heavy)
    return N_heavy * beta * grad_Ti_light
