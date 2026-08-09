"""The swappable contract between physics RHS code and the time integrator.

diffrax must appear ONLY in integrate/diffrax_backend.py. Any hand-rolled
replacement (integrate/custom_backend.py) implements the same `integrate(...)`
signature so swapping backends touches one file, not the physics code.

Contract rules (enforced by convention / debug assertions, not the type
system):
  * `rhs(t, state, args)` returns a State with the SAME pytree structure as
    `state` -- no side effects, no reliance on call order/caching.
  * No global/mutable state anywhere in physics/*.py -- any component
    "memory" must be threaded through `state` or static `args`/config, never
    a closure variable, since diffrax may retrace/reorder/vectorize calls.
"""

from __future__ import annotations

from typing import Any, Callable, Protocol

from bsting_lite.physics.state import State

RHS = Callable[[float, State, Any], State]


class IntegrateResult(Protocol):
    ts: Any
    ys: Any


class IntegrateBackend(Protocol):
    def __call__(
        self,
        rhs: RHS,
        state0: State,
        t0: float,
        t1: float,
        dt0: float,
        args: Any = None,
        **kwargs: Any,
    ) -> IntegrateResult: ...
