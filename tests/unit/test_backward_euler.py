"""Numerical-behavior tests for integrate/backward_euler.py, using small
synthetic (non-physics) RHS functions -- the point here is validating the
integrator itself (correctness, adaptive step growth, steady-state early
exit, saveat, failure handling), not physics, so these deliberately don't
go through build_rhs/a real grid.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from bsting_lite.integrate import backward_euler


def test_linear_decay_matches_analytic_solution():
    """dy/dt = -k*y, y(0)=1 -> y(t) = exp(-k*t). Backward Euler is only
    first-order accurate, so allow a modest tolerance, not machine
    precision. growth=1.0 (fixed step) here -- this test checks per-step
    truncation error, not the step-growth behavior (covered separately
    below), so keep dt from ballooning past what first-order accuracy over
    this short interval needs."""
    k = 2.0

    def rhs(t, y, args):
        return {"y": -k * y["y"]}

    state0 = {"y": jnp.array(1.0)}
    result = backward_euler.integrate(rhs, state0, t0=0.0, t1=1.0, dt0=1e-3, growth=1.0)
    y_final = result.ys["y"]
    assert jnp.allclose(y_final, jnp.exp(-k * 1.0), atol=1e-2)


def test_stiff_decay_reaches_steady_state_with_few_steps():
    """A genuinely stiff linear relaxation dy/dt = -k*(y - y_ss) with a
    large k. A fixed-step method matching the fastest timescale would need
    ~k*(t1-t0) steps; backward Euler's whole point is not needing that --
    check it reaches the steady state using far fewer accepted steps than
    that naive estimate, thanks to step growth (`growth > 1`)."""
    k = 1e4
    y_ss = 3.0
    t1 = 10.0

    def rhs(t, y, args):
        return {"y": -k * (y["y"] - y_ss)}

    state0 = {"y": jnp.array(0.0)}
    result = backward_euler.integrate(
        rhs, state0, t0=0.0, t1=t1, dt0=1e-6, growth=2.0, shrink=4.0,
        steady_state_atol=1e-6,
    )
    assert jnp.allclose(result.ys["y"], y_ss, atol=1e-4)
    naive_fixed_step_estimate = k * t1
    assert result.stats["num_accepted_steps"] < naive_fixed_step_estimate / 100
    assert result.stats["t_final"] < t1  # early-exited via steady_state_atol, didn't run to t1


def test_saveat_returns_trajectory_at_requested_times():
    k = 1.0

    def rhs(t, y, args):
        return {"y": -k * y["y"]}

    state0 = {"y": jnp.array(1.0)}
    saveat = [0.25, 0.5, 1.0]
    result = backward_euler.integrate(rhs, state0, t0=0.0, t1=1.0, dt0=1e-3, saveat=saveat, growth=1.2)

    assert result.ys["y"].shape == (3,)
    assert jnp.allclose(result.ts, jnp.asarray(saveat))
    expected = jnp.exp(-k * jnp.asarray(saveat))
    assert jnp.allclose(result.ys["y"], expected, atol=1e-2)


def test_step_size_actually_grows():
    """Not just correctness -- the whole point of this backend is that dt
    grows well past dt0 for a well-behaved problem, unlike a fixed-step
    method. Regression guard against accidentally disabling growth."""
    def rhs(t, y, args):
        return {"y": -1.0 * (y["y"] - 5.0)}

    state0 = {"y": jnp.array(0.0)}
    result = backward_euler.integrate(rhs, state0, t0=0.0, t1=100.0, dt0=1e-3, growth=1.5)
    assert result.stats["final_dt"] > 1.0  # >> dt0=1e-3, growth worked


def test_precondition_off_matches_default_call():
    """precondition defaults to False -- confirms passing it explicitly as
    False reproduces the exact same trajectory as never mentioning it at
    all (task #187's own "no regression for existing callers" guarantee)."""
    k = 1e4
    y_ss = 3.0

    def rhs(t, y, args):
        return {"y": -k * (y["y"] - y_ss)}

    state0 = {"y": jnp.array(0.0)}
    kwargs = dict(t0=0.0, t1=10.0, dt0=1e-6, growth=2.0, shrink=4.0, steady_state_atol=1e-6)
    baseline = backward_euler.integrate(rhs, state0, **kwargs)
    explicit_off = backward_euler.integrate(rhs, state0, precondition=False, **kwargs)
    assert jnp.array_equal(baseline.ys["y"], explicit_off.ys["y"])
    assert baseline.stats == explicit_off.stats


def test_precondition_preserves_converged_solution():
    """Jacobi preconditioning (task #187) is a residual rescaling, not a
    change to what counts as a root -- precondition=True must converge to
    the *same* answer as precondition=False, only (potentially) faster."""
    k = 1e4
    y_ss = 3.0

    def rhs(t, y, args):
        return {"y": -k * (y["y"] - y_ss)}

    state0 = {"y": jnp.array(0.0)}
    kwargs = dict(t0=0.0, t1=10.0, dt0=1e-6, growth=2.0, shrink=4.0, steady_state_atol=1e-6)
    unpreconditioned = backward_euler.integrate(rhs, state0, precondition=False, **kwargs)
    preconditioned = backward_euler.integrate(rhs, state0, precondition=True, **kwargs)
    assert jnp.allclose(unpreconditioned.ys["y"], y_ss, atol=1e-4)
    assert jnp.allclose(preconditioned.ys["y"], y_ss, atol=1e-4)


def test_precondition_helps_on_an_ill_conditioned_diagonal_system():
    """A 50-component *decoupled* (purely diagonal Jacobian) linear system
    with decay rates log-spread across 1 to 1e6 -- exactly the regime a
    Jacobi preconditioner is designed for (it's *exact* for a truly
    diagonal Jacobian, since diag(J)^-1 * J = I there, collapsing GMRES to
    effectively one iteration regardless of how spread out the rates are).
    Needs a genuinely wide, continuous spectrum, not just a handful of
    distinct values -- GMRES has finite termination in at most
    (number of distinct eigenvalues) iterations for a diagonalizable
    matrix, so a small system with only e.g. 4 distinct rates is too easy
    for unpreconditioned GMRES to already stay unaffected by conditioning
    at these small `newton_max_steps` budgets (checked directly: it isn't
    until the count of distinct eigenvalues is large that the gap shows up
    at all). With 50 components and a tight `newton_max_steps` budget,
    preconditioned still needs 0 shrinks; unpreconditioned needs several
    (checked directly: 11 at newton_max_steps=5, still 2 at 15) --
    demonstrating the intended benefit without depending on exact
    iteration counts that could shift with lineax/optimistix versions."""
    n = 50
    k = jnp.exp(jax.random.uniform(jax.random.PRNGKey(1), (n,), minval=jnp.log(1.0), maxval=jnp.log(1e6)))
    y_ss = jnp.linspace(1.0, 2.0, n)

    def rhs(t, y, args):
        return {"y": -k * (y["y"] - y_ss)}

    state0 = {"y": jnp.zeros(n)}
    kwargs = dict(
        t0=0.0, t1=10.0, dt0=1e-6, growth=3.0, shrink=4.0,
        newton_max_steps=8, steady_state_atol=1e-6,
    )
    preconditioned = backward_euler.integrate(rhs, state0, precondition=True, **kwargs)
    assert jnp.allclose(preconditioned.ys["y"], y_ss, atol=1e-2)
    assert preconditioned.stats["num_shrinks"] == 0

    try:
        unpreconditioned = backward_euler.integrate(rhs, state0, precondition=False, **kwargs)
    except RuntimeError:
        pass
    else:
        assert unpreconditioned.stats["num_shrinks"] > preconditioned.stats["num_shrinks"]


def test_precondition_tridiagonal_matches_diagonal_root_when_both_converge():
    """Task #200: the tridiagonal preconditioner is, like the diagonal one,
    just a residual rescaling (`_precondition_residual_tridiagonal`) -- so
    at a generous `newton_max_steps` budget where both variants actually
    converge, they must land on the *same* root. A 1D diffusive chain
    (`dy_i/dt = D*(y_{i-1} - 2y_i + y_{i+1}) - k*(y_i - y_ss[i])`, zero-flux
    ends) stands in for the real thermal-conduction Jacobian's own
    structure -- pure y-neighbor coupling (D) plus a local term (k) the
    preconditioner doesn't model, exactly mirroring how the real conduction
    operator's tridiagonal Jacobian coexists with other physics terms'
    contributions to the true residual Jacobian."""
    n = 30
    D = 1e4
    k = 1.0
    y_ss = jnp.linspace(1.0, 2.0, n)

    def rhs(t, y, args):
        yv = y["species"]["h+"]["pressure"]
        up = jnp.concatenate([yv[:, 1:, :], yv[:, -1:, :]], axis=1)
        down = jnp.concatenate([yv[:, :1, :], yv[:, :-1, :]], axis=1)
        dpdt = D * (up - yv) + D * (down - yv) - k * (yv - y_ss[None, :, None])
        return {"species": {"h+": {"pressure": dpdt}}}

    def build_coeffs(_state):
        j_up = jnp.full((1, n, 1), D).at[:, -1, :].set(0.0)
        j_down = jnp.full((1, n, 1), D).at[:, 0, :].set(0.0)
        return {"h+": (j_up, j_down)}

    state0 = {"species": {"h+": {"pressure": jnp.zeros((1, n, 1))}}}
    kwargs = dict(t0=0.0, t1=5.0, dt0=1e-6, growth=2.0, shrink=4.0, steady_state_atol=1e-8)
    tridiagonal = backward_euler.integrate(
        rhs, state0, precondition_tridiagonal_fn=build_coeffs, newton_max_steps=30, **kwargs
    )
    diagonal_ref = backward_euler.integrate(rhs, state0, precondition=False, newton_max_steps=30, **kwargs)
    assert jnp.allclose(
        tridiagonal.ys["species"]["h+"]["pressure"],
        diagonal_ref.ys["species"]["h+"]["pressure"],
        atol=1e-4,
    )


def test_precondition_tridiagonal_helps_where_diagonal_cannot():
    """The whole point of task #200: a diffusive (tridiagonal-Jacobian)
    system is exactly the case the existing diagonal (Jacobi) estimator is
    known-weak for, since it discards the y-neighbor coupling that *is*
    the stiffness here -- motivated directly by this project's own finding
    (PARITY.md, ny-resolution scan) that the real parallel thermal-
    conduction term's stiffness comes from that same y-coupling. At a tight
    `newton_max_steps` budget, the tridiagonal preconditioner (which models
    that coupling exactly, for the diffusive part of this synthetic
    problem) should need fewer shrinks than the diagonal one."""
    n = 30
    D = 1e4
    k = 1.0
    y_ss = jnp.linspace(1.0, 2.0, n)

    def rhs(t, y, args):
        yv = y["species"]["h+"]["pressure"]
        up = jnp.concatenate([yv[:, 1:, :], yv[:, -1:, :]], axis=1)
        down = jnp.concatenate([yv[:, :1, :], yv[:, :-1, :]], axis=1)
        dpdt = D * (up - yv) + D * (down - yv) - k * (yv - y_ss[None, :, None])
        return {"species": {"h+": {"pressure": dpdt}}}

    def build_coeffs(_state):
        j_up = jnp.full((1, n, 1), D).at[:, -1, :].set(0.0)
        j_down = jnp.full((1, n, 1), D).at[:, 0, :].set(0.0)
        return {"h+": (j_up, j_down)}

    state0 = {"species": {"h+": {"pressure": jnp.zeros((1, n, 1))}}}
    kwargs = dict(
        t0=0.0, t1=5.0, dt0=1e-6, growth=3.0, shrink=4.0,
        newton_max_steps=8, steady_state_atol=1e-8,
    )
    build_coeffs_fn = build_coeffs
    tridiagonal = backward_euler.integrate(rhs, state0, precondition_tridiagonal_fn=build_coeffs_fn, **kwargs)
    assert tridiagonal.stats["num_shrinks"] == 0

    try:
        diagonal = backward_euler.integrate(rhs, state0, precondition=True, **kwargs)
    except RuntimeError:
        pass
    else:
        assert diagonal.stats["num_shrinks"] > tridiagonal.stats["num_shrinks"]


def test_unrecoverable_step_raises():
    """An RHS whose Jacobian is exactly singular (dy/dt independent of y in
    a way that makes the backward Euler residual's Jacobian singular) can
    never let Newton converge -- confirm this fails loudly (matching
    diffrax_backend's throw=True convention) rather than silently returning
    a wrong answer."""
    def rhs(t, y, args):
        # d(residual)/dy = 1 - dt*d(rhs)/dy; rhs depends on `t` only, so
        # d(rhs)/dy = 0 and the residual Jacobian is just the identity --
        # NOT singular. Use a genuinely ill-posed rhs instead: one that
        # returns NaN outright, so no dt can ever produce a finite residual.
        return {"y": jnp.array(float("nan"))}

    state0 = {"y": jnp.array(1.0)}
    with pytest.raises(RuntimeError):
        backward_euler.integrate(rhs, state0, t0=0.0, t1=1.0, dt0=1e-3, dt_min=1e-8)
