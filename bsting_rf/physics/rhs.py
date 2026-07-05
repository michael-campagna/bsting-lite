"""The RHS: a fixed, direct composition of physics terms into dstate/dt.

Deliberately NOT a hermes-3/BOUT++-style dynamic component pipeline (see the
plan's RHS design note) -- physics terms are called directly in a fixed
order, once they exist. The only runtime on/off behavior is for drift terms,
gated by ``config.drift.enable_*`` flags.

For milestone 0 (plumbing only) this is an identity/no-op RHS: it returns a
State pytree of zeros with the same structure as the input, matching
hermes-3's convention that species with no active evolve_* component simply
don't change. This exercises the full State/Geometry/integrator plumbing
before any physics is ported.
"""

from __future__ import annotations

from typing import Any, Callable

import jax.numpy as jnp
import jax.tree_util as jtu

from bsting_rf.config.schema import RunConfig
from bsting_rf.grid.geometry import Geometry
from bsting_rf.physics.state import State

RHS = Callable[[float, State, Any], State]


def build_rhs(geometry: Geometry, config: RunConfig) -> RHS:
    """Closes over geometry/config; returns a pure rhs(t, state, args).

    Physics terms are added here directly, in fixed order, as they are
    ported (see the plan's build order). Drift terms are the sole exception:
    included via ``if config.drift.enable_*_drift:`` branches resolved at
    build time (not through a generic component mechanism).
    """

    def rhs(t: float, state: State, args: Any) -> State:
        dstate = jtu.tree_map(jnp.zeros_like, state)
        # Physics terms are added here in fixed order as they're ported:
        #   dstate = evolve_density(dstate, state, geometry, config)
        #   dstate = evolve_pressure(dstate, state, geometry, config)
        #   ...
        #   if config.drift.enable_diamagnetic_drift:
        #       dstate = diamagnetic_drift(dstate, state, geometry, config)
        return dstate

    return rhs


def assert_structure_preserved(rhs: RHS, t: float, state: State, args: Any) -> None:
    """Debug-mode check: rhs must return the same pytree structure it was given.

    Catches "a physics term silently added/removed a state key" bugs early
    during porting -- call this in tests, not on the hot path.
    """
    dstate = rhs(t, state, args)
    assert jtu.tree_structure(state) == jtu.tree_structure(dstate), (
        "rhs() changed the State pytree structure: "
        f"{jtu.tree_structure(state)} != {jtu.tree_structure(dstate)}"
    )
