"""Hand-rolled fixed-step RK4 backend -- proves the diffrax contract isn't
diffrax-shaped by accident. Implements the same `integrate(...)` signature as
diffrax_backend.integrate. Not tuned for the stiffness hermes-3 handles via
BDF-family solvers; a fallback if diffrax proves hard to debug/tune, not the
default.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import jax.tree_util as jtu

from bsting_lite.integrate.interface import RHS
from bsting_lite.physics.state import State


class IntegrateResult(NamedTuple):
    ts: Any
    ys: Any


def _rk4_step(rhs: RHS, t: float, dt: float, y: State, args: Any) -> State:
    k1 = rhs(t, y, args)
    y2 = jtu.tree_map(lambda a, b: a + 0.5 * dt * b, y, k1)
    k2 = rhs(t + 0.5 * dt, y2, args)
    y3 = jtu.tree_map(lambda a, b: a + 0.5 * dt * b, y, k2)
    k3 = rhs(t + 0.5 * dt, y3, args)
    y4 = jtu.tree_map(lambda a, b: a + dt * b, y, k3)
    k4 = rhs(t + dt, y4, args)
    return jtu.tree_map(
        lambda y, k1, k2, k3, k4: y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4),
        y, k1, k2, k3, k4,
    )


def integrate(
    rhs: RHS,
    state0: State,
    t0: float,
    t1: float,
    dt0: float,
    args: Any = None,
    **kwargs: Any,
) -> IntegrateResult:
    n_steps = int(jnp.ceil((t1 - t0) / dt0))
    dt = (t1 - t0) / n_steps

    def body(carry, _):
        t, y = carry
        y = _rk4_step(rhs, t, dt, y, args)
        return (t + dt, y), None

    (t_final, y_final), _ = jax.lax.scan(body, (t0, state0), None, length=n_steps)
    return IntegrateResult(ts=t_final, ys=y_final)
