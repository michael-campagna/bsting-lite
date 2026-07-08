"""diffrax-based integrator backend -- the only file that imports diffrax.

Default solver is Kvaerno5 (implicit, adaptive), matching the stiffness
hermes-3 handles via SUNDIALS pvode/cvode (BDF-family). Solver choice is a
parameter, not hardcoded, so swapping is a config change.

Kvaerno5's Newton iteration (via its `root_finder`) defaults to
`lineax.AutoLinearSolver`, which picks a dense direct solve: it materializes
the neq x neq Jacobian and factorizes it. At bsting_rf's real grid sizes
(neq ~2e5 for the W7-X production grid) this attempts a multi-terabyte
allocation and OOMs. The per-Newton-step system only ever needs
Jacobian-vector products, which are available matrix-free via autodiff, so
`_implicit_solver` swaps in `lineax.GMRES` -- an iterative solver that only
calls the JVP, never forms the matrix.
"""

from __future__ import annotations

from typing import Any

import diffrax
import lineax
import optimistix

from bsting_rf.integrate.interface import RHS
from bsting_rf.physics.state import State

_EXPLICIT_SOLVERS = {
    "Tsit5": diffrax.Tsit5,
    "Dopri5": diffrax.Dopri5,
}


def _implicit_solver(rtol: float, atol: float, newton_max_steps: int) -> diffrax.Kvaerno5:
    # diffrax.VeryChord (the default root_finder) caches the Jacobian linear
    # operator/solver state across Newton iterations (the "chord" trick) --
    # that cached state isn't a valid pytree when the linear solver is
    # GMRES in this diffrax/lineax version, so use optimistix.Newton
    # instead, which recomputes (matrix-free) each iteration.
    root_finder = optimistix.Newton(
        rtol=rtol,
        atol=atol,
        linear_solver=lineax.GMRES(rtol=rtol, atol=atol, max_steps=newton_max_steps),
    )
    return diffrax.Kvaerno5(root_finder=root_finder)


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
    newton_max_steps: int = 100,
):
    if solver_name == "Kvaerno5":
        solver = _implicit_solver(rtol, atol, newton_max_steps)
    else:
        solver = _EXPLICIT_SOLVERS[solver_name]()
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
