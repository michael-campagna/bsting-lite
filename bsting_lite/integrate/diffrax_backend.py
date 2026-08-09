"""diffrax-based integrator backend -- the only file that imports diffrax.

Default solver is Kvaerno5 (implicit, adaptive), matching the stiffness
hermes-3 handles via SUNDIALS pvode/cvode (BDF-family). Solver choice is a
parameter, not hardcoded, so swapping is a config change.

Kvaerno5's Newton iteration (via its `root_finder`) defaults to
`lineax.AutoLinearSolver`, which picks a dense direct solve: it materializes
the neq x neq Jacobian and factorizes it. At bsting_lite's real grid sizes
(neq ~2e5 for the W7-X production grid) this attempts a multi-terabyte
allocation and OOMs. The per-Newton-step system only ever needs
Jacobian-vector products, which are available matrix-free via autodiff, so
`_implicit_solver` swaps in `lineax.GMRES` -- an iterative solver that only
calls the JVP, never forms the matrix.
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import diffrax
import jax.numpy as jnp
import jax.tree_util as jtu
import lineax
import optimistix

from bsting_lite.integrate.interface import RHS
from bsting_lite.physics.state import State

_EXPLICIT_SOLVERS = {
    "Tsit5": diffrax.Tsit5,
    "Dopri5": diffrax.Dopri5,
}


class _ChunkedResult(NamedTuple):
    """Same shape as backward_euler.IntegrateResult (`.ts`/`.ys`/`.stats`),
    kept as a separate local class rather than importing that one so the two
    backend modules stay independent -- see integrate/interface.py's own
    docstring on why diffrax must never leak outside this file."""

    ts: Any
    ys: Any
    stats: dict[str, Any]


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
    on_output: Callable[[float, State], None] | None = None,
    return_trajectory: bool = True,
):
    if solver_name == "Kvaerno5":
        solver = _implicit_solver(rtol, atol, newton_max_steps)
    else:
        solver = _EXPLICIT_SOLVERS[solver_name]()
    term = diffrax.ODETerm(lambda t, y, a: rhs(t, y, a))
    stepsize_controller = diffrax.PIDController(rtol=rtol, atol=atol)
    saveat = saveat or diffrax.SaveAt(t1=True)

    targets = saveat.subs.ts
    if on_output is None or targets is None:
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
            saveat=saveat,
        )

    # Checkpointed path: rather than one diffeqsolve call spanning every
    # output target (which only returns -- or raises with nothing usable --
    # after the *entire* t0->t1 span completes), run one diffeqsolve per
    # target and call `on_output` after each successfully-reached one, so
    # the caller (cli/run.py) can persist the trajectory to disk
    # incrementally -- matching real BOUT++/hermes-3's own per-nout
    # dump-write behavior: a run that fails partway still leaves every
    # already-reached output on disk instead of nothing.
    #
    # Splitting the integration this way would normally reset diffrax's
    # adaptive step-size controller back to `dt0` at every single output,
    # which is wasteful for a many-output run. Avoided via diffrax's own
    # checkpoint/resume mechanism: `SaveAt(controller_state=True,
    # solver_state=True, made_jump=True)` returns that internal state, fed
    # back into the next chunk's `diffeqsolve(..., controller_state=...,
    # solver_state=..., made_jump=..., dt0=None)` call so the PID
    # controller keeps its step-size history across chunk boundaries.
    # Verified this reproduces a single whole-span diffeqsolve call to
    # float32 precision on a scalar test ODE before wiring in (only 4 extra
    # accepted steps out of 26, from being forced to land exactly on each
    # chunk boundary -- the same thing real BOUT++ does at every nout too).
    # task #195 follow-up: diffeqsolve is @eqx.filter_jit'd, which -- per its
    # own docstring -- holds every non-array argument static and only traces
    # actual JAX/NumPy arrays. t0/t1/dt0 below are plain Python floats (a
    # fresh `t_target` value every loop iteration), so without wrapping them
    # in jnp.asarray() every single output forces an entirely new XLA trace
    # +compile -- the exact same root cause task #181 found and fixed in
    # integrate/backward_euler.py's own per-output loop (there: a fresh
    # Python closure with no jit at all; here: real jit whose cache can
    # never hit because the "static" args differ every call). Each leftover
    # compiled executable stays resident in GPU memory (XLA doesn't
    # proactively evict), which is what caused job 2893094's
    # `helios_orthofix_diffrax_noconduction` run to `RESOURCE_EXHAUSTED:
    # CUDA_ERROR_OUT_OF_MEMORY` after 93 outputs despite the underlying
    # physics being perfectly healthy (thermal_conduction=false, no
    # divergence) -- a slow GPU-memory leak, not a numerical failure.
    #
    # task #213 follow-up: a SEPARATE, still-live memory-retention leak
    # (not a recompile -- the fix above already ensures the cache hits)
    # sits right here: `saved_ys.append(y)` below kept every output's
    # full-domain state array alive in a live Python list for the entire
    # run, even though `cli/run.py` (this function's only real caller)
    # never reads the returned `ys`/`ts` -- it already persists every
    # output incrementally via `on_output` (task #175). `return_trajectory`
    # (default `True`, matching backward_euler.py's own parameter of the
    # same name and for the same reason) lets a caller that truly doesn't
    # need the in-memory trajectory back opt out of retaining it.
    targets = sorted(float(t) for t in targets)
    y = state0
    t_prev = jnp.asarray(t0)
    controller_state = None
    solver_state = None
    made_jump = None
    total_accepted = 0
    total_rejected = 0
    saved_ts: list[float] = []
    saved_ys: list[State] = []
    for t_target in targets:
        t_target_arr = jnp.asarray(t_target)
        sol = diffrax.diffeqsolve(
            term,
            solver,
            t0=t_prev,
            t1=t_target_arr,
            dt0=(jnp.asarray(dt0) if controller_state is None else None),
            y0=y,
            args=args,
            stepsize_controller=stepsize_controller,
            max_steps=max_steps,
            saveat=diffrax.SaveAt(
                t1=True, solver_state=True, controller_state=True, made_jump=True
            ),
            solver_state=solver_state,
            controller_state=controller_state,
            made_jump=made_jump,
        )
        y = jtu.tree_map(lambda a: a[-1], sol.ys)
        controller_state = sol.controller_state
        solver_state = sol.solver_state
        made_jump = sol.made_jump
        total_accepted += int(sol.stats["num_accepted_steps"])
        total_rejected += int(sol.stats["num_rejected_steps"])
        t_prev = t_target_arr
        if return_trajectory:
            saved_ts.append(t_target)
            saved_ys.append(y)
        on_output(t_target, y)

    if return_trajectory:
        ts = jnp.asarray(saved_ts)
        ys = jtu.tree_map(lambda *leaves: jnp.stack(leaves, axis=0), *saved_ys)
    else:
        ts = t_prev
        ys = y
    return _ChunkedResult(
        ts=ts,
        ys=ys,
        stats={"num_accepted_steps": total_accepted, "num_rejected_steps": total_rejected},
    )
