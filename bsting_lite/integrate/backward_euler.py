"""Adaptive-step backward Euler integrator -- an L-stable, unconditionally
A-stable (for linear problems) implicit backend, well suited to driving a
stiff system toward a steady state with large steps rather than the small
steps a high-order adaptive method (diffrax's Kvaerno5) needs to control
local truncation error. diffrax must appear ONLY in
integrate/diffrax_backend.py -- this module has zero diffrax dependency,
matching integrate/interface.py's swappable-backend contract.

Each step solves the implicit equation

    y_{n+1} - y_n - dt * rhs(t_n + dt, y_{n+1}, args) = 0

via a matrix-free Newton/GMRES solve -- the same optimistix.Newton +
lineax.GMRES combination diffrax_backend.py's own `_implicit_solver` uses,
for the same reason (bsting_lite's real grid sizes make materializing a
dense Jacobian a multi-terabyte allocation; GMRES only ever needs
Jacobian-vector products, available matrix-free via autodiff).

Step-size control is a simple pseudo-transient-continuation (PTC /
switched-evolution-relaxation) rule: grow `dt` by `growth` after every step
whose Newton solve converges within `newton_max_steps`, shrink by `shrink`
and retry the *same* step otherwise. This -- not a smaller fixed step -- is
what actually makes backward Euler reach a steady state faster than a
truncation-error-limited method: backward Euler only has to stay *stable*
far from the answer, not *accurate*, so nothing stops `dt` from growing by
orders of magnitude once the solution is settling down. A fixed tiny `dt`
would be no faster than any other method here.

`steady_state_atol`, if given, adds an early exit: once
``max(|rhs(t, y, args)|) < steady_state_atol``, the loop stops immediately
rather than integrating on to `t1` -- for a genuine steady-state run this is
where most of the wall-clock win actually comes from.

The per-segment stepping loop (`_integrate_segment`) is a single
`jax.lax.while_loop` so it JITs and runs on GPU as one dispatched kernel,
matching the rest of bsting_lite's speed-on-GPU design goal. `saveat`
support (needed by `cli/run.py` to write a multi-snapshot trajectory dump,
matching diffrax's `SaveAt(ts=...)`) is built on top of that jitted
primitive at the Python level: one `_integrate_segment` call per
consecutive pair of requested save times, not a fixed-size in-loop save
buffer -- simpler, and `len(saveat)` is always small (`nout`), so the
per-segment JIT dispatch overhead doesn't matter.

`integrate(..., precondition=True)` (task #187, opt-in, default `False`)
turns on Jacobi preconditioning of the Newton-GMRES linear solve --
added after real `thermal_conduction=true` production runs (parallel heat
conduction, one of the stiffest terms in edge-plasma fluid codes) were
found to stall for hours on a real GPU without completing a single further
output, traced to this solve having *no* preconditioning at all (unlike
real hermes-3's own PETSc SNES `beuler`, which always uses one). See
`_precondition_residual`'s own docstring for why it's implemented as a
residual rescaling rather than through `lineax.GMRES`'s own preconditioner
option (that option exists, but is structurally unreachable through
`optimistix.Newton`'s public API -- confirmed by reading its source, not
assumed), and `integrate`'s own docstring for the parameter itself.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import lineax
import optimistix

from bsting_lite.integrate.interface import RHS
from bsting_lite.physics.rhs import apply_thermal_conduction_tridiagonal_preconditioner
from bsting_lite.physics.state import State


class IntegrateResult(NamedTuple):
    ts: Any
    ys: Any
    stats: dict[str, Any]


def _residual_inf_norm(y: State) -> jnp.ndarray:
    leaves = jtu.tree_leaves(y)
    if not leaves:
        return jnp.array(0.0)
    return jnp.max(jnp.stack([jnp.max(jnp.abs(leaf)) for leaf in leaves]))


def _newton_solver(rtol: float, atol: float, newton_max_steps: int) -> optimistix.Newton:
    return optimistix.Newton(
        rtol=rtol,
        atol=atol,
        linear_solver=lineax.GMRES(rtol=rtol, atol=atol, max_steps=newton_max_steps),
    )


def _be_residual(y_next: State, args: tuple) -> State:
    t_next, y_n, dt, rhs, rhs_args = args
    f = rhs(t_next, y_next, rhs_args)
    return jtu.tree_map(lambda yn1, yn, fv: yn1 - yn - dt * fv, y_next, y_n, f)


def _rademacher_batch(y: State, key: jax.Array, n_probes: int) -> State:
    """Same distribution as a single Rademacher-like draw, but every leaf
    gets an extra leading ``n_probes`` batch axis -- built once so all
    probes can be run through a single ``jax.vmap``'d JVP (see
    ``_estimate_residual_diagonal``) instead of ``n_probes`` separately
    unrolled ``jax.jvp`` traces."""
    leaves, treedef = jtu.tree_flatten(y)
    keys = jax.random.split(key, len(leaves))
    new_leaves = [
        jax.random.rademacher(k, (n_probes,) + leaf.shape, dtype=leaf.dtype)
        for k, leaf in zip(keys, leaves)
    ]
    return jtu.tree_unflatten(treedef, new_leaves)


def _estimate_residual_diagonal(
    residual_fn: Callable[[State, Any], State], y: State, args: Any, n_probes: int, key: jax.Array,
) -> State:
    """Hutchinson stochastic diagonal estimator for ``diag(d residual_fn / dy)``
    at ``y`` -- ``diag(J) ~= mean_k v_k * (J @ v_k)`` over Rademacher (i.i.d.
    +-1) probe vectors ``v_k``, unbiased since ``E[v_i * v_j] = delta_ij``
    for independent Rademacher components. Matrix-free (only needs ``J @ v``
    products, available via ``jax.jvp`` without ever materializing ``J``) --
    the same reason GMRES itself is used for the outer linear solve on
    bsting_lite's production grid sizes (see this module's own docstring).

    ``n_probes`` is a small, fixed Python int -- a handful of probes (this
    module defaults to 6, see ``integrate``'s own docstring) is standard
    practice for a *preconditioner* diagonal estimate: it only needs to be
    directionally useful, not exact -- unlike an exact diagonal (which
    would need one JVP per unknown, i.e. O(state size) probes, far too
    expensive at production grid sizes), a noisy Hutchinson estimate still
    captures the dominant per-point stiffness scale (e.g. a large local
    `kappa_par` value) well enough to meaningfully improve GMRES's
    convergence rate.

    The ``n_probes`` JVPs are computed via a single ``jax.vmap`` over a
    batched probe axis, not a Python ``for`` loop over separate
    ``jax.jvp`` calls (the original implementation) -- each JVP retraces
    ``residual_fn``'s *entire* RHS pipeline (every physics term, FCI
    transform, boundary condition -- already a large computational graph),
    so unrolling ``n_probes`` of them produces ``n_probes`` separately
    compiled copies of that graph, all nested inside the segment/shrink/
    Newton/GMRES loops this function is itself called from. Confirmed to
    matter in practice: a real production run (thermal_conduction=true,
    no vorticity/Laplacian solve at all, so this isn't about differentiating
    through an inner iterative solve) with the unrolled version made
    dramatically *less* progress in the same walltime than no
    preconditioning at all -- consistent with most of that walltime going
    into one XLA compile of the bloated unrolled graph rather than into
    stepping. ``vmap`` instead traces the JVP once, parameterized over the
    batch axis, so compiled graph size no longer scales with `n_probes`.
    """
    v = _rademacher_batch(y, key, n_probes)

    def _jvp_at(v_i: State) -> State:
        _, jv = jax.jvp(lambda z: residual_fn(z, args), (y,), (v_i,))
        return jtu.tree_map(lambda vi, jvi: vi * jvi, v_i, jv)

    contributions = jax.vmap(_jvp_at)(v)
    return jtu.tree_map(lambda c: jnp.mean(c, axis=0), contributions)


def _safe_reciprocal(diag: jnp.ndarray, floor: float) -> jnp.ndarray:
    """1/diag, with |diag| floored away from 0 (sign-preserving) so a
    near-zero diagonal estimate (e.g. a grid point where this step's
    residual happens to be locally insensitive to that point's own value)
    can't blow up the rescaled residual."""
    sign = jnp.where(diag >= 0, 1.0, -1.0)
    return sign / jnp.maximum(jnp.abs(diag), floor)


def _precondition_residual(
    residual_fn: Callable[[State, Any], State], inv_diag: State,
) -> Callable[[State, Any], State]:
    """Wraps ``residual_fn`` with a diagonal (Jacobi) rescaling --
    ``y -> residual_fn(y) * inv_diag`` -- mathematically equivalent to
    left-preconditioning the Newton linear solve by ``diag(J)^-1`` (a
    standard Jacobi preconditioner), but implemented as a residual
    transformation rather than through ``lineax.GMRES``'s own
    ``options={"preconditioner": ...}`` mechanism.

    That mechanism is real (confirmed from ``lineax.GMRES``'s own
    docstring) but structurally unreachable here: ``optimistix.Newton``'s
    internal ``step()`` (``optimistix/_solver/newton_chord.py``) calls
    ``lx.linear_solve(jac, fx, self.linear_solver, throw=False)`` with no
    ``options=`` argument at all -- confirmed by reading that source
    directly, not assumed -- so there is no public way to hand a
    preconditioner through ``optimistix.root_find``'s own ``options=``
    parameter down to the underlying GMRES call (only ``lower``/``upper``
    bound-clipping options are read from it). Wrapping the residual instead
    sidesteps that gap entirely and needs no optimistix/lineax-internal
    plumbing: since ``inv_diag`` is applied elementwise and is (assumed)
    everywhere nonzero, ``residual_fn(y) * inv_diag == 0 <=> residual_fn(y)
    == 0`` -- the root is *exactly* unchanged, only the conditioning of the
    linearized system GMRES solves at each Newton iterate changes. This is
    the mechanism that makes the whole feature safe to add as opt-in
    (task #187): with ``precondition=False`` (the default), none of this
    module's new code runs at all, so an already-validated run's `dt`/`y`
    trajectory is bit-for-bit identical to before this task; with it
    enabled, the *converged* trajectory should also match (same roots),
    only step-to-step wall-clock time and GMRES iteration counts change.
    """
    def wrapped(y_next: State, args: Any) -> State:
        r = residual_fn(y_next, args)
        return jtu.tree_map(lambda ri, di: ri * di, r, inv_diag)

    return wrapped


def _precondition_residual_tridiagonal(
    residual_fn: Callable[[State, Any], State],
    coeffs: dict[str, tuple[jnp.ndarray, jnp.ndarray]],
    dt: jnp.ndarray,
) -> Callable[[State, Any], State]:
    """Task #200: the non-diagonal analogue of ``_precondition_residual``
    above -- same "wrap the residual, don't touch optimistix/lineax
    internals" mechanism (see that function's docstring for why: ``lineax
    .GMRES``'s own preconditioner option is real but structurally
    unreachable through ``optimistix.Newton``), but left-multiplying by
    ``M^-1`` where ``M = I - dt*J_tridiag`` (a per-(x,z)-pencil tridiagonal
    solve along y, ``physics.rhs.apply_thermal_conduction_tridiagonal_
    preconditioner``) instead of a plain diagonal rescaling. ``M`` is
    invertible by construction (Thomas algorithm requires it), so
    ``M^-1 residual_fn(y) == 0 <=> residual_fn(y) == 0`` -- the root is
    exactly unchanged, same safety argument as the diagonal case, just a
    better-conditioned linear solve for GMRES at each Newton iterate.
    """
    def wrapped(y_next: State, args: Any) -> State:
        r = residual_fn(y_next, args)
        return apply_thermal_conduction_tridiagonal_preconditioner(r, coeffs, dt)

    return wrapped


class _Carry(NamedTuple):
    t: jnp.ndarray
    y: State
    dt: jnp.ndarray
    n_steps: jnp.ndarray
    n_shrinks: jnp.ndarray
    steady: jnp.ndarray
    failed: jnp.ndarray
    dt_ceiling: jnp.ndarray
    ceiling_age: jnp.ndarray


@functools.partial(
    jax.jit,
    static_argnames=(
        "rhs", "rtol", "atol", "max_steps", "newton_max_steps",
        "growth", "shrink", "dt_max", "dt_min", "steady_state_atol",
        "precondition", "precondition_probes", "precondition_rhs",
        "precondition_diagonal_fn", "precondition_tridiagonal_fn", "debug",
        "ceiling_memory", "ceiling_safety", "ceiling_forget_after",
    ),
)
def _integrate_segment(
    rhs: RHS,
    y0: State,
    t0: float,
    t1: float,
    dt0: float,
    args: Any,
    rtol: float,
    atol: float,
    max_steps: int,
    newton_max_steps: int,
    growth: float,
    shrink: float,
    dt_max: float | None,
    dt_min: float,
    steady_state_atol: float | None,
    precondition: bool,
    precondition_probes: int,
    precondition_rhs: RHS | None,
    precondition_diagonal_fn: Callable[[State], State] | None,
    precondition_tridiagonal_fn: Callable[[State], dict[str, tuple[jnp.ndarray, jnp.ndarray]]] | None = None,
    debug: bool = False,
    ceiling_memory: bool = True,
    ceiling_safety: float = 0.9,
    ceiling_forget_after: int = 25,
) -> _Carry:
    """Adaptive backward Euler from t0 to t1, as one jax.lax.while_loop.

    Wrapped in a module-level jax.jit (rhs and all scalar config marked
    static) so this compiles ONCE per distinct (rhs, config) pair and the
    compiled executable is reused across every boundary call in `integrate`'s
    for-loop below -- previously cond_fn/body_fn were fresh Python closures
    created on every call with no jax.jit anywhere in this module, so JAX's
    compilation cache could never hit and every boundary forced a full XLA
    recompile. Confirmed via a standalone repro with jax_log_compiles: an
    unwrapped version logged one "Compiling jit(while)" per call (60/60),
    while a module-level-jax.jit version logged exactly 1 across 60 calls.
    Each unfreed recompiled executable stays resident in GPU memory (JAX/XLA
    doesn't proactively evict compiled kernels), which is the leading
    explanation for the CUDA_ERROR_OUT_OF_MEMORY [executable_name='jit_while']
    crashes seen after ~46 output boundaries on long-surviving runs.
    """
    root_finder = _newton_solver(rtol, atol, newton_max_steps)
    t1_arr = jnp.asarray(t1)
    dt_max_arr = jnp.asarray(dt_max) if dt_max is not None else jnp.inf

    # Opt-in Jacobi preconditioning (task #187): estimate diag(d f/dy) --
    # the RHS's own Jacobian diagonal, which is dt-INDEPENDENT -- ONCE per
    # _integrate_segment call (at y0), rather than re-estimating
    # diag(d residual/dy) = diag(1 - dt*df/dy) fresh on every accepted-step
    # attempt inside body_fn. It's combined with each step's *actual*
    # dt_try via plain elementwise arithmetic inside body_fn below (see
    # there), not baked into diag_f itself: a single fixed dt for the
    # *residual's* diagonal was tried and found numerically wrong, since
    # diag(1 - dt*df/dy) scales linearly with dt, and dt grows by orders
    # of magnitude within one segment (the whole point of `growth`) -- any
    # one fixed dt either under- or over-preconditions depending how far
    # the actual per-step dt has drifted from it (confirmed by two failing
    # variants of test_precondition_helps_on_an_ill_conditioned_diagonal_
    # system: dt0 too small gave ~no preconditioning, dt_max/full-span too
    # large gave massive over-preconditioning that broke convergence
    # entirely). diag(df/dy) itself has no such dt-dependence, so it's
    # safe to hold fixed for a whole segment.
    #
    # `precondition_diagonal_fn`, if given (cli/run.py wires in
    # physics.rhs.build_thermal_conduction_diagonal for real runs), is
    # used INSTEAD of the generic Hutchinson stochastic estimator below.
    # This is deliberate, not just an optimization: a 6-probe Hutchinson
    # estimate of diag(df/dy) over a whole-RHS pipeline with O(1e5-1e6)
    # degrees of freedom is extremely noisy, and was found -- on a real,
    # spatially-varying (non-uniform) production-like state, as opposed to
    # the uniform state early local repros happened to use -- to make
    # Newton/GMRES converge *worse* than no preconditioning at all, not
    # just fail to help (confirmed via a local CPU repro: an
    # unpreconditioned segment finished in 77s; the same segment with the
    # Hutchinson estimator hadn't finished after 15+ minutes). The exact,
    # noise-free, physics-informed diagonal from
    # `build_thermal_conduction_diagonal` targets specifically the one
    # term (Spitzer-Harm parallel heat conduction, kappa_par ~ T**2.5)
    # this project's own production runs identified as the actual
    # stiffness driver, and is a deliberate no-op everywhere else, rather
    # than guessing at terms with no such evidence. The Hutchinson
    # fallback below is kept only for callers with no physics-specific
    # diagonal available (this module's own synthetic-system unit tests).
    if precondition:
        if precondition_diagonal_fn is not None:
            diag_f = precondition_diagonal_fn(y0)
        else:
            diag_key = jax.random.PRNGKey(0)
            diag_rhs = rhs if precondition_rhs is None else precondition_rhs

            def _f_only(z: State, a: Any) -> State:
                t_z, rhs_args_z = a
                return diag_rhs(t_z, z, rhs_args_z)

            diag_f = _estimate_residual_diagonal(
                _f_only, y0, (jnp.asarray(t0), args), precondition_probes, diag_key,
            )
    else:
        diag_f = None

    # Task #200: tridiagonal-along-y preconditioner coefficients, computed
    # once per segment at y0 for the same reason diag_f is above (dt-
    # independent; see that comment block). Mutually exclusive with the
    # diagonal estimator above -- both target exactly the same leaves
    # (thermal-conducting species' pressure), so composing them makes no
    # sense; precondition_tridiagonal_fn, if given, takes priority.
    if precondition_tridiagonal_fn is not None:
        tridiag_coeffs = precondition_tridiagonal_fn(y0)
    else:
        tridiag_coeffs = None

    def cond_fn(c: _Carry) -> jnp.ndarray:
        not_done = c.t < t1_arr - 1e-12 * jnp.abs(t1_arr)
        return not_done & ~c.steady & ~c.failed & (c.n_steps < max_steps)

    def body_fn(c: _Carry) -> _Carry:
        dt_try = jnp.minimum(c.dt, t1_arr - c.t)
        dt_try = jnp.minimum(dt_try, dt_max_arr)

        if tridiag_coeffs is not None:
            residual_fn = _precondition_residual_tridiagonal(_be_residual, tridiag_coeffs, dt_try)
        elif precondition:
            # diag(d residual/dy) = 1 - dt*diag(df/dy), with dt = this
            # step's actual dt_try -- plain elementwise ops, no JVP.
            denom = jtu.tree_map(lambda df: 1.0 - dt_try * df, diag_f)
            inv_diag = jtu.tree_map(lambda d: _safe_reciprocal(d, atol), denom)
            residual_fn = _precondition_residual(_be_residual, inv_diag)
        else:
            residual_fn = _be_residual

        def newton_at(dt_val):
            sol = optimistix.root_find(
                residual_fn, root_finder, c.y,
                args=(c.t + dt_val, c.y, dt_val, rhs, args),
                max_steps=newton_max_steps, throw=False,
            )
            ok = sol.result == optimistix.RESULTS.successful
            return sol.value, ok, sol.stats["num_steps"]

        def shrink_cond(state):
            _dt_val, _y_next, ok, n_shrink, _iters = state
            return jnp.logical_not(ok) & (_dt_val > dt_min) & (n_shrink < 30)

        def shrink_body(state):
            dt_val, _y_next, _ok, n_shrink, _iters = state
            dt_val = dt_val / shrink
            y_next, ok, iters = newton_at(dt_val)
            return dt_val, y_next, ok, n_shrink + 1, iters

        y_next0, ok0, iters0 = newton_at(dt_try)
        dt_final, y_next, ok, n_shrink_used, iters_used = jax.lax.while_loop(
            shrink_cond, shrink_body, (dt_try, y_next0, ok0, jnp.asarray(0), iters0)
        )

        failed = jnp.logical_not(ok)
        t_next = jnp.where(ok, c.t + dt_final, c.t)
        y_next = jtu.tree_map(lambda a, b: jnp.where(ok, a, b), y_next, c.y)
        # Task #212 follow-up: taper the growth factor by how hard the just-
        # accepted Newton solve worked, instead of always growing by the
        # full fixed `growth` -- found while investigating why Eos (a much
        # smaller device than Helios, ~6x higher parallel-conduction
        # stiffness from its shorter field-line connection length even with
        # T_e=T_i matched, see PARITY.md task #212) sat in a sawtooth right
        # at its dt stability ceiling: growing blindly by 1.5x every step
        # means the step *right before* a failure is indistinguishable from
        # any other, so the controller always overshoots by roughly the
        # same margin, paying for a full failed Newton solve + shrink-retry
        # every time it does. `sol.stats["num_steps"]` (how many Newton
        # iterations the accepted solve actually needed) is a leading
        # indicator of proximity to that ceiling -- a solve that converged
        # in a handful of iterations has headroom and should grow at the
        # full rate, one that used most of `newton_max_steps` is already
        # near the edge of the convergence basin and should barely grow at
        # all. `growth ** (1 - iters/newton_max_steps)` interpolates
        # smoothly between `growth` (iters=0) and 1.0 (iters=newton_max_steps)
        # -- cheap (one pow, no extra Newton solves) and a strict no-op
        # (growth_eff == growth) whenever iters==0, so it can't regress the
        # already-validated Helios trajectory, which never comes close to
        # exhausting its Newton budget.
        growth_eff = growth ** (1.0 - jnp.clip(iters_used, 0, newton_max_steps) / newton_max_steps)
        dt_grown = jnp.minimum(dt_final * growth_eff, dt_max_arr)

        # Task #212 follow-up 2: the taper above only softens growth using
        # the *accepted* (post-shrink) solve's iteration count, which is
        # almost always low -- the accepted solve ran at a much smaller
        # dt than the one that just failed, so it converges easily and
        # growth_eff comes out close to the unshrunk `growth`. That sends
        # dt right back up toward the same dt_try that just failed within
        # a handful of steps, which fails again, shrinks again, and
        # repeats -- a sawtooth confirmed directly on a real production
        # trajectory (Eos, t~750-950: total_shrinks climbed ~1 per 4-5
        # accepted steps, dt capped around 1-2 instead of the ~8-10 a
        # smoothly-growing segment reaches). Fix: remember the smallest
        # dt_try that has actually failed Newton convergence (`dt_
        # ceiling`), and clamp future growth to stay just under it
        # (`ceiling_safety`) instead of blindly re-attempting the same
        # already-known-bad value every cycle. The true stiffness ceiling
        # isn't fixed for a whole trajectory (it visibly rises and falls
        # as the physics evolves -- e.g. Helios's own validated runs climb
        # smoothly for long stretches with zero shrinks), so the memory is
        # deliberately forgotten (reset to "no limit") after
        # `ceiling_forget_after` consecutive clean (no-shrink) steps,
        # letting the controller periodically re-test higher values at
        # the cost of at most one renewed failure per forget window,
        # rather than paying that cost every single growth cycle. A no-op
        # whenever no shrink has ever happened (dt_ceiling stays +inf), so
        # already-validated trajectories that never shrink are bit-for-
        # bit unaffected.
        if ceiling_memory:
            had_shrink = n_shrink_used > 0
            new_ceiling = jnp.where(had_shrink, jnp.minimum(c.dt_ceiling, dt_try), c.dt_ceiling)
            new_age = jnp.where(had_shrink, jnp.asarray(0), c.ceiling_age + jnp.where(ok, 1, 0))
            forget = new_age >= ceiling_forget_after
            new_ceiling = jnp.where(forget, jnp.asarray(jnp.inf), new_ceiling)
            new_age = jnp.where(forget, jnp.asarray(0), new_age)
            dt_grown = jnp.where(
                jnp.isfinite(new_ceiling), jnp.minimum(dt_grown, new_ceiling * ceiling_safety), dt_grown,
            )
        else:
            new_ceiling = c.dt_ceiling
            new_age = c.ceiling_age

        steady = c.steady
        if steady_state_atol is not None:
            res = _residual_inf_norm(rhs(t_next, y_next, args))
            steady = ok & (res < steady_state_atol)

        if debug:
            # Root-cause diagnostics for the original thermal_conduction
            # stall (task #187): live per-accepted-step-attempt visibility
            # into t/dt/shrinks, since jax.lax.while_loop gives no
            # progress at all until the whole segment finishes or fails --
            # confirmed both the unpreconditioned baseline and the
            # analytically-preconditioned run stall at the *identical*
            # point (t=750 on the real Helios production grid), meaning
            # the stall isn't a GMRES/Newton-conditioning problem at all;
            # this print is how to see what actually happens there instead
            # (dt collapsing towards dt_min, shrink count exploding, etc.)
            jax.debug.print(
                "step attempt: t={t:.6e} dt_try={dt_try:.6e} ok={ok} "
                "n_shrink_used={n_shrink} dt_final={dt_final:.6e} "
                "iters_used={iters_used} growth_eff={growth_eff:.4f} "
                "dt_grown={dt_grown:.6e} n_steps={n_steps} total_shrinks={total_shrinks} "
                "dt_ceiling={dt_ceiling:.6e} ceiling_age={ceiling_age}",
                t=c.t, dt_try=dt_try, ok=ok, n_shrink=n_shrink_used, dt_final=dt_final,
                iters_used=iters_used, growth_eff=growth_eff,
                dt_grown=dt_grown, n_steps=c.n_steps + jnp.where(ok, 1, 0),
                total_shrinks=c.n_shrinks + n_shrink_used,
                dt_ceiling=new_ceiling, ceiling_age=new_age,
            )

        return _Carry(
            t=t_next, y=y_next, dt=dt_grown,
            n_steps=c.n_steps + jnp.where(ok, 1, 0),
            n_shrinks=c.n_shrinks + n_shrink_used,
            steady=steady,
            failed=c.failed | failed,
            dt_ceiling=new_ceiling,
            ceiling_age=new_age,
        )

    init = _Carry(
        t=jnp.asarray(t0), y=y0, dt=jnp.asarray(dt0),
        n_steps=jnp.asarray(0), n_shrinks=jnp.asarray(0),
        steady=jnp.asarray(False), failed=jnp.asarray(False),
        dt_ceiling=jnp.asarray(jnp.inf), ceiling_age=jnp.asarray(0),
    )
    return jax.lax.while_loop(cond_fn, body_fn, init)


def integrate(
    rhs: RHS,
    state0: State,
    t0: float,
    t1: float,
    dt0: float,
    args: Any = None,
    rtol: float = 1e-5,
    atol: float = 1e-8,
    max_steps: int = 10_000,
    newton_max_steps: int = 50,
    growth: float = 1.5,
    shrink: float = 4.0,
    dt_max: float | None = None,
    dt_min: float = 1e-14,
    steady_state_atol: float | None = None,
    saveat: Sequence[float] | None = None,
    on_output: Callable[..., None] | None = None,
    precondition: bool = False,
    precondition_probes: int = 6,
    precondition_rhs: RHS | None = None,
    precondition_diagonal_fn: Callable[[State], State] | None = None,
    precondition_tridiagonal_fn: Callable[[State], dict[str, tuple[jnp.ndarray, jnp.ndarray]]] | None = None,
    debug: bool = False,
    ceiling_memory: bool = True,
    ceiling_safety: float = 0.9,
    ceiling_forget_after: int = 25,
    return_trajectory: bool = True,
    **kwargs: Any,
) -> IntegrateResult:
    """Adaptive backward Euler, t0 -> t1. `saveat`, if given, is a plain
    sequence of times to snapshot the state at (like diffrax's
    `SaveAt(ts=...)`, but backend-agnostic -- no diffrax type dependency).
    Raises RuntimeError if any segment's Newton solve never recovers even
    after shrinking to `dt_min`, or if `max_steps` is hit first -- matching
    diffrax_backend.integrate's fail-loud behavior (`throw=True` there) so
    callers don't have to check two different failure conventions.

    `on_output`, if given, is called with `(t, y, dt=dt)` right after each
    successfully-reached boundary in the loop below -- i.e. strictly
    *before* any later boundary's failure could raise, so a caller using
    this to persist output incrementally (cli/run.py) never loses an
    already-converged segment just because a subsequent one fails. This
    needed no restructuring of the loop itself: it already steps one
    boundary at a time carrying `dt`/`y` forward exactly the way real
    BOUT++ does between its own nout outputs -- `on_output` just taps that
    existing loop rather than changing its control flow.

    `precondition` (task #187, default `False`): opt-in Jacobi
    preconditioning of the Newton-GMRES linear solve, added after real
    production runs with `thermal_conduction=true` (parallel heat
    conduction -- one of the stiffest terms in edge-plasma fluid codes,
    Spitzer-Harm `kappa_par ~ T^2.5`) were found to stall for hours on a
    real GPU without completing a single further output, traced to this
    module's Newton-GMRES solve having *no* preconditioning at all (unlike
    real hermes-3's own PETSc SNES `beuler`, which always uses one). See
    `_precondition_residual`'s own docstring for the mechanism (a residual
    rescaling, since `optimistix.Newton` doesn't expose a way to reach
    `lineax.GMRES`'s own preconditioner option) and `_estimate_residual_
    diagonal`'s for the matrix-free diagonal estimate driving it.
    Default `False` so every already-validated run's trajectory is
    bit-for-bit unaffected by this feature's existence -- turning it on
    changes iteration counts/wall-clock time only, not the converged
    trajectory (same roots, see `_precondition_residual`'s docstring).

    `precondition_rhs`, if given, is used *instead of* `rhs` only for the
    diagonal-estimate probes (never for the real Newton residual, which
    always uses `rhs`) -- lets a caller (cli/run.py) hand in a cheaper,
    approximate rhs (built via `physics.rhs.build_rhs(...,
    freeze_phi_gradient=True)`) for those probes specifically, avoiding
    `jax.jvp`-through-the-adaptive-Chebyshev-solve cost that made a naive
    `precondition=True` slower than no preconditioning at all on a real
    production run. Defaults to `None`, meaning "reuse `rhs`" -- existing
    callers (including this module's own unit tests, whose synthetic rhs
    functions have no such split) are unaffected.

    `precondition_diagonal_fn`, if given, replaces the generic Hutchinson
    stochastic diagonal estimator entirely with an exact, physics-informed
    one -- see `_integrate_segment`'s own docstring paragraph on this for
    why the Hutchinson estimator (used when this is `None`, the default)
    was found to make convergence *worse* than no preconditioning at all
    on a real production-scale state, and `physics.rhs.build_thermal_
    conduction_diagonal` for the concrete function cli/run.py wires in
    here for real runs.

    `precondition_tridiagonal_fn` (task #200), if given, takes priority
    over both `precondition_diagonal_fn` and the Hutchinson estimator:
    instead of a diagonal (Jacobi) rescaling, it left-preconditions the
    Newton-GMRES solve by solving the linearized parallel-conduction
    Jacobian's tridiagonal-along-y structure directly (`physics.rhs.
    apply_thermal_conduction_tridiagonal_preconditioner`, via `_precondition
    _residual_tridiagonal`) -- capturing the y-neighbor coupling the
    diagonal estimator discards, motivated by this project's own finding
    that ny (parallel) resolution matters more than nx for this term's
    stiffness. `precondition` itself is ignored when this is given (no
    need to also set it). See `physics.rhs.build_thermal_conduction_
    tridiagonal` for the concrete function cli/run.py wires in here, and
    `operators/tridiag.py`'s module docstring for why this is a
    bsting_lite-only mechanism (real hermes-3's analogous InvertParDiv is
    never compiled for FCI/stellarator grids).

    `ceiling_memory` (task #212 follow-up 2, default `True`): once a step's
    Newton solve fails at some `dt_try` and has to shrink, future growth is
    clamped to `ceiling_safety * dt_try` instead of being allowed to grow
    straight back up into the same known-bad value every ~4-5 steps (the
    sawtooth this project's own Eos production runs showed: total_shrinks
    climbing ~1 per 4-5 accepted steps, dt capped around 1-2 rather than the
    ~8-10 a smoothly-growing segment reaches). The memory is forgotten
    (reset to "no limit") after `ceiling_forget_after` consecutive clean
    (no-shrink) steps, so a stiffness ceiling that later relaxes doesn't
    stay pessimistically capped forever -- see `_integrate_segment`'s own
    comment block for the full mechanism. Strictly a no-op for any
    trajectory that never shrinks (Helios's own validated runs), so this
    can't regress already-validated behavior; only ever reduces wasted
    shrink-retries on trajectories that do shrink repeatedly.

    `return_trajectory` (task #213 follow-up, default `True` to preserve
    existing behavior): whether to accumulate and return the full per-
    boundary trajectory (`IntegrateResult.ys`/`.ts`) at all. When `saveat`
    is given, every accepted boundary's full-domain state was being kept
    alive via `saved.append(y)` for the *entire* run regardless of whether
    the caller ever reads `sol.ys` -- a plain live-Python-reference memory
    retention, not a JIT-recompilation issue (already ruled out; task
    #181's fix already ensures `_integrate_segment` compiles exactly once).
    Root-caused via a production 104x90x256 run that died with
    `RESOURCE_EXHAUSTED: Unable to allocate workspace for geqrf` at
    *exactly* output 64 on three independent process restarts regardless of
    the simulated time each restarted from (t=16000/32000/48000) --
    output-count-proportional, time-independent memory growth is the
    signature of a retained-reference leak, not a numerical or compile-
    cache problem. `cli/run.py` never reads `sol.ys`/`sol.ts` (only
    `sol.stats`, for the final wall-clock/step-count print) since it
    already persists every output incrementally via `on_output` (task
    #175's crash-safe writer) -- passing `return_trajectory=False` there
    is a pure no-op on the written output, only removing the redundant
    in-memory copy. Callers that DO want the full trajectory back (tests,
    interactive use) get the exact prior behavior unchanged at the default.
    """
    boundaries = sorted(set(saveat)) if saveat is not None else [t1]
    boundaries = [b for b in boundaries if t0 < b <= t1]
    if not boundaries or boundaries[-1] < t1 - 1e-12:
        boundaries.append(t1)

    y = state0
    t = t0
    dt = dt0
    saved = []
    total_steps = 0
    total_shrinks = 0

    for t_next in boundaries:
        carry = _integrate_segment(
            rhs, y, t, t_next, dt, args, rtol, atol, max_steps,
            newton_max_steps, growth, shrink, dt_max, dt_min, steady_state_atol,
            precondition, precondition_probes, precondition_rhs, precondition_diagonal_fn,
            precondition_tridiagonal_fn, debug,
            ceiling_memory, ceiling_safety, ceiling_forget_after,
        )
        if bool(carry.failed):
            raise RuntimeError(
                f"backward_euler: Newton solve failed to recover even after shrinking "
                f"below dt_min={dt_min:.3e} (t={float(carry.t):.6e}, target t1={t_next:.6e})"
            )
        reached = float(carry.t)
        if not bool(carry.steady) and reached < t_next - 1e-9 * max(abs(t_next), 1.0):
            raise RuntimeError(
                f"backward_euler: max_steps={max_steps} reached at t={reached:.6e} "
                f"(target t1={t_next:.6e}) without converging"
            )
        y = carry.y
        t = reached
        dt = float(carry.dt)
        total_steps += int(carry.n_steps)
        total_shrinks += int(carry.n_shrinks)
        if on_output is not None:
            on_output(t, y, dt=dt)
        if saveat is not None and return_trajectory:
            saved.append(y)
        if bool(carry.steady):
            break

    if saveat is not None and return_trajectory:
        ts = jnp.asarray(boundaries[: len(saved)])
        while len(saved) < len(boundaries):
            saved.append(y)
        ys = jtu.tree_map(lambda *leaves: jnp.stack(leaves, axis=0), *saved)
        ts = jnp.asarray(boundaries)
    else:
        ts = jnp.asarray(t)
        ys = y

    stats = {"num_accepted_steps": total_steps, "num_shrinks": total_shrinks, "final_dt": dt, "t_final": t}
    return IntegrateResult(ts=ts, ys=ys, stats=stats)
