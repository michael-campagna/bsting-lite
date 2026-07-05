"""diffrax-based integrator backend -- the only file that imports diffrax.

Default solver is Kvaerno5 (implicit, adaptive), matching the stiffness
hermes-3 handles via SUNDIALS pvode/cvode (BDF-family). Solver choice is a
parameter, not hardcoded, so swapping is a config change.
"""

from __future__ import annotations

from typing import Any

import diffrax

from bsting_rf.integrate.interface import RHS
from bsting_rf.physics.state import State

_SOLVERS = {
    "Kvaerno5": diffrax.Kvaerno5,
    "Tsit5": diffrax.Tsit5,
    "Dopri5": diffrax.Dopri5,
}


def integrate(
    rhs: RHS,
    state0: State,
    t0: float,
    t1: float,
    dt0: float,
    args: Any = None,
    solver_name: str = "Kvaerno5",
    rtol: float = 1e-5,
    atol: float = 1e-8,
    max_steps: int = 100_000,
    saveat: diffrax.SaveAt | None = None,
):
    solver_cls = _SOLVERS[solver_name]
    solver = solver_cls()
    term = diffrax.ODETerm(lambda t, y, a: rhs(t, y, a))
    stepsize_controller = diffrax.PIDController(rtol=rtol, atol=atol)
    return diffrax.diffeqsolve(
        term,
        solver,
        t0=t0,
        t1=t1,
        dt0=dt0,
        y0=state0,
        args=args,
        stepsize_controller=stepsize_controller,
        max_steps=max_steps,
        saveat=saveat or diffrax.SaveAt(t1=True),
    )
