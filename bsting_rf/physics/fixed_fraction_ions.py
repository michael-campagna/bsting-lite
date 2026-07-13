"""Fixed-fraction impurity density, ported from hermes-3's
fixed_fraction_ions.cxx: a species' density is set to a constant fraction
of the electron density every step -- an algebraic closure, structurally
identical to quasineutral.py's own density override (not a transport
equation). Confirmed from source: ``set(state["species"][name]["density"],
Ne * fraction)`` -- a plain overwrite, not an accumulated source.

Independent of physics/fixed_fraction_radiation.py's own radiated-power
component -- real hermes-3 computes Ni = fraction*Ne internally for the
radiated-power formula regardless of whether a matching FixedFractionIons
species is even declared. Ported anyway since it's a real, distinct,
separately-registered component (useful if something else needs this
species' density as a real tracked field, e.g. a future quasineutrality
check or diagnostic).
"""

from __future__ import annotations

import jax.numpy as jnp


def fixed_fraction_density(Ne: jnp.ndarray, fraction: float) -> jnp.ndarray:
    return fraction * Ne
