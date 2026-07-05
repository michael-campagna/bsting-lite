"""State pytree schema.

Mirrors hermes-3's ``state["species"][name][field]`` nesting, but only for
quantities that are genuinely time-integrated (density, momentum, pressure
per species; vorticity). Everything else hermes-3 computes into its shared
`state` each RHS call (velocity, temperature, phi, collision rates, ...) is a
local/intermediate value recomputed inside the RHS pipeline here too, not
part of this pytree -- see physics/rhs.py.

A plain dict of arrays is already a valid JAX pytree, so no custom
registration is needed for v1. All state construction is isolated here so
that upgrading to an `equinox.Module` later (if dict overhead ever matters) is
a one-file change.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

State = dict[str, Any]


def zeros_like_shape(shape: tuple[int, int, int], species: tuple[str, ...]) -> State:
    """Build a State pytree of zeros for the given species, with no vorticity field.

    Species field sets are not uniform in general (e.g. an electron species
    under quasineutral/zero_current closure carries only pressure, not
    density/momentum) -- callers that need a non-uniform field set per
    species should build the dict directly rather than through this helper.
    """
    z = jnp.zeros(shape)
    return {
        "species": {
            name: {"density": z, "momentum": z, "pressure": z} for name in species
        },
        "fields": {},
    }


def add_vorticity(state: State, shape: tuple[int, int, int]) -> State:
    return {**state, "fields": {**state["fields"], "vorticity": jnp.zeros(shape)}}


def tree_structure_matches(a: State, b: State) -> bool:
    import jax.tree_util as jtu

    return jtu.tree_structure(a) == jtu.tree_structure(b)
