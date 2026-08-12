"""Vorticity, ported from hermes-3's vorticity.cxx -- the component that
makes the electrostatic potential Phi self-consistent (evolved from Vort)
instead of prescribed (physics/drifts.py's ExB terms, validated earlier
against hermes-3's own ``adhoc_potential``).

Two pieces, matching ``Vorticity::transform``/``Vorticity::finally``:

1. ``solve_phi``: the Boussinesq-approximation Laplacian invert
   (``operators/laplacian.py``) plus the "Pi_hat" ion-pressure correction
   (``diamagnetic_polarisation=true``, the real default): the equation is
   actually solved for ``phi + Pi_hat``, then ``Pi_hat`` subtracted --
   confirmed from source, ``phi = phiSolver->solve(tosolve, phi_plus_pi) -
   Pi_hat`` where ``Pi_hat = sum_species P*(AA/average_atomic_mass/charge)``.
   Since this project's Laplacian invert already uses plain zero-Dirichlet
   boundary rows regardless of ``phi_plus_pi``'s own boundary values
   (default `flags=0` -- see operators/laplacian.py's own docstring/test),
   the guess/boundary-averaging machinery in the real vorticity.cxx has no
   effect here and is not replicated. This simplification is deliberately
   carried forward to the nonzero-Dirichlet case too:
   ``dirichlet_value_inner``/``dirichlet_value_outer`` (see ``solve_phi``'s
   own docstring) are applied directly as ``phi_plus_pi``'s own boundary
   value, not corrected for ``Pi_hat``'s own value at the boundary the way
   real hermes-3's own averaging step effectively does -- consistent with,
   not a new gap beyond, the zero-value case's own existing simplification.
2. ``vort_sources``: the real, default-on physics feeding ``ddt(Vort)``
   and each charged species' ``energy_source`` --

   - **diamagnetic** (default true) in its FCI ``diamagnetic_bracketform``
     (default true) form: for every charged species with pressure set,
     ``DivJdia_species = 2*bracket(logB, P, ARAKAWA)*bracket_factor``,
     added to ``ddt(Vort)`` (``diamagnetic_vort_source``, wired into
     ``rhs.py``). ``vorticity.cxx`` *also* writes ``+P*DivJdia_species``
     (only if ``diamagnetic_polarisation``, the real default)
     ``- P*2*bracket(logB, phi)*bracket_factor`` (unconditional) to each
     species' ``energy_source`` (``diamagnetic_energy_source`` below,
     wired into ``rhs.py`` via ``_apply_vorticity_diamagnetic``) -- this
     *is* correctly visible to species pressure within the same ``rhs()``
     call (component ordering is a non-issue here: confirmed via
     ``component_scheduler.cxx`` and a direct C++ call-counter probe --
     see ``diamagnetic_energy_source``'s own docstring for a real, earlier
     bug this project had here instead, a missing ``bracket_factor``).
     This is a genuinely different bracket term from
     ``physics/drifts.py::diamagnetic_drift_sources`` (which uses
     ``T*X/charge``, not plain ``P``) -- both are real, separate,
     simultaneously-active pieces of hermes-3's diamagnetic physics.
   - **exb_advection** (default true, ``exb_advection_simplified=true``
     default): ``Div_n_bxGrad_f_B_XPPM(Vort, phi)*bracket_factor``, which
     for FCI is exactly ``physics/drifts.py::exb_advection_term`` reused
     with ``X=Vort`` -- confirmed the same FCI-collapse applies (the
     operator doesn't care what field it's advecting).
   - **parallel current** (always active, not gated by a flag): ``jpar =
     sum_charged_species (Z/A)*NV``; ``ddt(Vort) += Div_par(jpar)`` using
     the plain single-argument ``Coordinates::Div_par`` (``operators/
     parallel.py::div_par_single``), not ``Div_par_mod``.
   - **phi_dissipation**/**vort_dissipation** (phi_dissipation defaults
     true, "[Recommended]"): confirmed from source to be a genuine no-op
     for FCI meshes specifically -- ``FV::Div_par(f, 0.0, wave_speed)``'s
     FCI branch is ``return ::Div_par(f_in, v_in)`` (the plain two-field
     form), completely ignoring ``wave_speed_in``, and with the velocity
     argument passed as the literal ``0.0`` this reduces to exactly zero
     regardless of ``f``. Confirmed empirically too (see
     tests/parity/test_vorticity_vs_hermes3.py) -- turning
     phi_dissipation on/off in an otherwise-identical hermes-3 run produces
     bit-identical ``ddt(Vort)``. Not implemented here since it cannot
     contribute anything.
   - Not implemented (real default-*off* numerical terms, zero unless a
     user explicitly opts in): viscosity, viscosity_par, hyper-viscosity,
     collisional_friction, phi_sheath_dissipation, damp_core_vorticity,
     split_n0. Not implemented (electromagnetic, separate scope):
     Apar/Apar_flutter corrections.
"""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp

from bsting_lite.fci.transform import FCITransform, ydown, yup
from bsting_lite.grid.geometry import Geometry
from bsting_lite.operators.laplacian import (
    BandedFactorization,
    LaplacianFactorization,
    apply_laplacian_factorization,
    build_laplacian_coeffs,
    solve_laplacian_dense_fixed_krylov,
    solve_laplacian_dense_preconditioned,
    solve_laplacian_per_plane,
    solve_laplacian_variational,
    solve_laplacian_variational_banded,
    solve_laplacian_variational_chebyshev_adaptive,
)
from bsting_lite.operators.parallel import div_par_single
from bsting_lite.operators.perpendicular import arakawa_bracket, bracket_std
from bsting_lite.physics.drifts import exb_advection_term


def sheath_phi_boundary_value(Te_boundary_col: jnp.ndarray, AA_electron: float) -> jnp.ndarray:
    """The Te-dependent j=0-sheath radial (X) boundary value for phi,
    ``sheath_boundary=true`` (real hermes-3, vorticity.cxx ~line
    408-410): ``sheathmult * z_average(Te)`` at the boundary-adjacent real
    column, ``sheathmult = log(0.5*sqrt(1/(Me_over_Mp*pi)))`` (uses ONLY
    the electron mass ratio -- no Ge/wall_potential term here, unlike
    ``sheath_boundary_parallel.py``'s own, separate, PARALLEL/Y sheath
    potential formula, which this is not the same thing as). ``Te_boundary_
    col`` is the single x-row (shape ``(1, ny, nz)``) of electron
    temperature at the real grid column immediately inside the boundary
    (``Te[mxg]`` for the inner side, ``Te[nx-mxg-1]`` for the outer side)
    -- the caller is responsible for slicing the right column and for
    broadcasting this function's ``(1, ny, 1)`` return back across the
    boundary row and all z.
    """
    sheathmult = jnp.log(0.5 * jnp.sqrt(1.0 / (AA_electron * jnp.pi)))
    teavg = jnp.mean(Te_boundary_col, axis=-1, keepdims=True)
    return sheathmult * teavg


def relax_phi_boundary_ddt(phi_boundary: jnp.ndarray, target: jnp.ndarray, timescale: float) -> jnp.ndarray:
    """``phi_boundary_relax=true``'s continuous-time reinterpretation (see
    ``config/schema.py::PhiBoundaryCondition``'s own docstring for why this
    isn't a bit-for-bit port of the real C++'s discrete-event weight
    formula): a genuine relaxation ODE, ``d(phi_boundary)/dt = (target -
    phi_boundary) / timescale``, exactly mirroring ``physics/
    relax_potential.py``'s own already-established pattern for phi1
    itself. ``target`` is the real C++'s own Neumann-consistent target
    (the z-averaged phi value at the boundary-adjacent real column,
    matching ``vorticity.cxx``'s own ``phivalue`` -- see the module
    docstring's phi_boundary_relax description) -- callers build this the
    same way as ``sheath_phi_boundary_value``'s own column-slice-then-
    z-average pattern, just averaging phi instead of Te.
    """
    return (target - phi_boundary) / timescale


def pi_hat(
    pressures_charges_AAs: list[tuple[jnp.ndarray, float, float]], average_atomic_mass: float,
) -> jnp.ndarray:
    """``sum_species P*(AA/average_atomic_mass/charge)`` -- only species
    with nonzero charge contribute (guard against division by zero is the
    caller's job, matching ``diamagnetic_polarisation``'s own
    ``fabs(charge) > 1e-5`` guard)."""
    total = 0.0
    for P, charge, AA in pressures_charges_AAs:
        total = total + P * (AA / average_atomic_mass / charge)
    return total


def solve_phi(
    Vort: jnp.ndarray,
    pi_hat_field: jnp.ndarray,
    geometry: Geometry,
    average_atomic_mass: float = 1.0,
    x0: jnp.ndarray | None = None,
    factorization: LaplacianFactorization | None = None,
    method: str = "dense",
    variational_diagonal: jnp.ndarray | None = None,
    banded_factorization: BandedFactorization | None = None,
    chebyshev_lambda_min: float | None = None,
    chebyshev_lambda_max: float | None = None,
    chebyshev_degree: int = 200,
    chebyshev_chunk_degree: int | None = None,
    chebyshev_max_degree: int | None = None,
    chebyshev_tol: float = 1e-8,
    chebyshev_atol: float = 1e-12,
    chebyshev_cg_preconditioner: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
    dense_preconditioned_degree: int = 20,
    dense_fixed_krylov_degree: int = 20,
    dense_fixed_krylov_dim: int = 20,
    dirichlet_value_inner: jnp.ndarray | float = 0.0,
    dirichlet_value_outer: jnp.ndarray | float = 0.0,
    **gmres_kwargs,
) -> jnp.ndarray:
    """Returns phi. ``pi_hat_field`` is ``pi_hat(...)``'s output, or 0.0 if
    ``diamagnetic_polarisation`` is off.

    ``method`` (default ``"dense"``): which Laplacian-invert discretization
    to use for ``phi + pi_hat_field``'s equation. **Five of these are wired
    into ``RunConfig.vorticity_laplacian_method``/``physics/rhs.py`` as
    production choices: ``"dense"``, ``"banded"``, ``"chebyshev"``,
    ``"dense_fixed_krylov"``, ``"relax"``.** The remaining three
    (``"variational"``, ``"chebyshev_cg"``, ``"dense_preconditioned"``)
    are still directly callable here -- validated numerical primitives
    exercised by ``tests/parity/test_laplacian_variational_vs_dense.py`` --
    but were dropped from the production dispatch: ``"variational"`` is the
    same discretization ``"banded"`` already matches to machine precision,
    faster and exact; ``"chebyshev_cg"`` is dominated by plain
    ``"chebyshev"``; ``"dense_preconditioned"`` hangs under real ``diffrax``
    trajectories (see its own entry below) and ``"dense_fixed_krylov"``
    supersedes its one legitimate standalone use case at a fraction of the
    time.

    - ``"dense"``: the BOUT-dev-ported discretization
      (``operators/laplacian.py::apply_laplacian``) -- keep using this for
      any hermes-3 validation, since it's the discretization that
      actually matches real hermes-3 numbers. ``factorization`` (optional):
      a precomputed ``LaplacianFactorization``
      (``operators/laplacian.py::factorize_laplacian_per_plane``), built
      once from this same ``geometry``/``average_atomic_mass`` and reused
      across every call -- the operator doesn't depend on ``Vort`` at all,
      only the right-hand side does, so there's no need to re-solve from
      scratch every time. ``physics/rhs.py::build_rhs`` builds this once
      and passes it in; falls back to the (much slower on a real curved
      grid) iterative per-call solve when not given, e.g. for direct/
      standalone use.
    - ``"variational"``: the energy-functional/matrix-free-CG
      discretization (``operators/laplacian.py::solve_laplacian_
      variational``) -- a genuinely different (symmetric by construction)
      discretization of the same continuum equation. Expected to agree
      with ``"dense"`` to a few significant digits, not machine precision
      (see tests/parity/test_laplacian_variational_vs_dense.py). Has no
      large closed-over dense factorization at all, which is what fixes
      diffrax's tracing-scaling problem on a large grid --
      ``factorization``/``gmres_kwargs`` (restart) are ignored for this
      method; pass ``tol``/``atol``/``maxiter`` (CG's own) via
      ``gmres_kwargs`` instead. ``variational_diagonal`` (optional): a
      precomputed Jacobi-preconditioner diagonal (``operators/
      laplacian.py::variational_diagonal``) -- like ``factorization``
      above, this depends only on ``geometry``/``average_atomic_mass``,
      never on ``Vort``, so ``physics/rhs.py::build_rhs`` builds it once
      and passes it in; recomputed fresh (still cheap -- 4 matvec calls,
      not per-grid-point) when not given.
    - ``"banded"``: the banded-Cholesky discretization (``operators/
      laplacian.py::solve_laplacian_variational_banded``) -- the same
      discretization/equation as ``"variational"`` (same energy
      functional, same discrete operator), just solved via a precomputed
      banded Cholesky factorization instead of CG -- agrees with
      ``"variational"`` to machine precision, and requires
      ``banded_factorization`` (a precomputed ``BandedFactorization``,
      built once by ``physics/rhs.py::build_rhs`` via
      ``operators/laplacian.py::factorize_laplacian_variational_banded``
      -- required, no iterative fallback for this method).
    - ``"chebyshev"``: same equation/discretization as ``"variational"``,
      solved via standalone Chebyshev semi-iteration (``operators/
      laplacian.py::solve_laplacian_variational_chebyshev_adaptive``) --
      no CG wrapper, so none of CG's own per-iteration global reductions.
      Always runs until the residual actually satisfies
      ``chebyshev_tol``/``chebyshev_atol`` (or ``chebyshev_max_degree`` is
      hit), never a bare fixed degree -- a fixed-degree run can silently
      under-converge on a grid whose condition number needs more steps
      than the default provides, so the default path doesn't take that
      risk. ``chebyshev_lambda_min``/``chebyshev_lambda_max`` (required in
      practice -- computed once by ``physics/rhs.py::build_rhs`` via
      ``operators/laplacian.py::compute_laplacian_eigenvalue_bounds``,
      same pattern as ``variational_diagonal`` above; falls back to
      computing them fresh, expensive, for direct/standalone use only).
      ``chebyshev_chunk_degree`` (default derived from the exact
      eigenvalue bounds) sets how many steps run between residual checks.
      ``chebyshev_degree`` is accepted but unused here -- kept only
      because ``solve_laplacian_variational_chebyshev`` (the underlying
      fixed-degree primitive) is still directly callable/tested on its own.

      On tuning ``chebyshev_tol``/``chebyshev_atol``: this method's own
      accuracy vs `dense` is completely dominated by the "variational"
      discretization's own face-averaging floor (see
      `VORTICITY_SCALING_COMPARISON.md`), not by residual precision --
      tightening the target past ``~1e-4`` buys essentially nothing in
      real accuracy while costing real time. `RunConfig`'s own production
      defaults (`vorticity_chebyshev_tol`/`vorticity_chebyshev_atol`) are
      tuned to `1e-4`/`1e-8` accordingly -- this function's own bare
      defaults stay at the more conservative `1e-8`/`1e-12` for direct/
      standalone use, where the caller hasn't necessarily made the same
      grid-specific tradeoff decision.
    - ``"dense_preconditioned"``: solves ``"dense"``'s own equation exactly
      (matrix-free GMRES on ``apply_laplacian``, like the
      no-``factorization`` fallback below) but preconditioned by Chebyshev
      semi-iteration on ``energy_functional``'s cheap SPD structure
      (``operators/laplacian.py::solve_laplacian_dense_preconditioned``)
      instead of a plain Jacobi diagonal -- gives ``"dense"``'s own
      accuracy (three to four orders of magnitude tighter than
      ``"variational"``/``"chebyshev"``/``"banded"``'s own gap from
      ``"dense"``, since there's no discretization difference to begin
      with) without needing ``factorize_laplacian_per_plane``'s large
      per-plane dense factorization. Reuses ``chebyshev_lambda_min``/
      ``chebyshev_lambda_max`` (same underlying eigenvalue bounds
      ``"chebyshev"`` needs -- computed once, same as above).
      ``dense_preconditioned_degree`` (default 20): the preconditioner's
      own fixed Chebyshev degree -- like ``"chebyshev_cg"``'s
      preconditioner, this only needs to accelerate GMRES's own
      residual-checked outer loop, not fully converge on its own, so a
      modest fixed degree is standard practice here (unlike a primary
      fixed-degree solve). ``tol``/``atol``/``restart``/``maxiter`` (via
      ``gmres_kwargs``) are this method's own GMRES controls, same
      convention as the no-``factorization`` ``"dense"`` fallback.

      **Not suitable for diffrax trajectory integration.** Validated as a
      standalone/one-off solve, but selecting it as
      ``config.vorticity_laplacian_method`` for a real ``diffrax``-driven
      run hangs: diffrax's implicit solver (``Kvaerno5``) differentiates
      through the entire ``rhs()`` every Newton iteration, and nesting
      that autodiff through this method's own GMRES-with-Chebyshev-
      preconditioner (an iterative solve nested inside another iterative
      solve) does not scale the way plain forward evaluation does. Use
      ``"chebyshev"``, ``"banded"``, or ``"relax"`` for real diffrax runs;
      reach for ``"dense_preconditioned"`` only for a direct,
      non-integrated call to ``solve_phi`` (e.g. a one-off high-precision
      phi solve for analysis, not inside a physics RHS driven by diffrax).
    - ``"dense_fixed_krylov"`` (confirmed diffrax-compatible): same
      equation and same Chebyshev-on-``energy_functional`` preconditioner
      as ``"dense_preconditioned"``, but via a hand-rolled, fixed-size
      (static ``dense_fixed_krylov_dim``, no residual-based stopping)
      Arnoldi/GMRES instead of ``jax.scipy.sparse.linalg.gmres``'s dynamic
      ``while_loop`` -- see ``operators/laplacian.py::
      solve_laplacian_dense_fixed_krylov``'s own docstring for why fixing
      the Krylov subspace dimension in advance (not just having a good
      preconditioner) is what determines `diffrax` compatibility for this
      class of method. Starts from a ``"chebyshev"`` solve as ``x0`` when
      none is given.

      Standalone on a real curved grid: closes ``chebyshev``'s own
      accuracy gap from `dense` substantially at
      ``dense_fixed_krylov_dim=30``/``dense_fixed_krylov_degree=20``, at a
      fraction of ``dense_preconditioned``'s per-call cost. This is
      currently the best available balance of accuracy and
      `diffrax`-usability among the GMRES-flavored methods; still
      newer/less battle-tested than ``"chebyshev"``/``"banded"``/
      ``"relax"``, so validate on your own grid before relying on it for
      a long production run.
    - ``"chebyshev_cg"``: same equation/discretization as ``"variational"``,
      but preconditions CG with a fixed-degree Chebyshev polynomial
      application (``operators/laplacian.py::build_chebyshev_
      preconditioner``) instead of Jacobi -- the third alternative after
      Jacobi and multigrid, and unlike ``"chebyshev"`` above, this nests a
      low-degree Chebyshev apply inside CG's own outer loop rather than
      replacing CG entirely. ``chebyshev_cg_preconditioner`` (required in
      practice): the precomputed ``M(r)`` callable, built once by
      ``physics/rhs.py::build_rhs`` via ``build_chebyshev_preconditioner``
      from the same ``geometry``/``average_atomic_mass``, same pattern as
      ``variational_diagonal``/``banded_factorization`` above; CG's own
      ``tol``/``atol``/``maxiter`` come from ``gmres_kwargs``, same as
      ``"variational"``.

    ``dirichlet_value_inner``/``dirichlet_value_outer`` (default 0.0,
    matching this project's long-established Dirichlet(0) default): the
    radial (X) boundary VALUE for phi's own Laplacian solve on each side
    independently -- generalizes real hermes-3's own ``sheath_boundary``/
    ``phi_boundary_relax`` (see ``config/schema.py::PhiBoundaryCondition``
    for the three modes and ``physics/rhs.py`` for how these arrays get
    built). Wired for 4 of the 5 production methods:

    - ``"dense"``/``"dense_fixed_krylov"``/``"dense_preconditioned"``
      (all three built on ``apply_laplacian``'s own operator): the value
      is set via ``b``'s own boundary rows below, in the SAME "value at
      the cell FACE between the guard and first real column" convention
      real hermes-3 itself uses (``interpolate_sheath_o1``-style:
      ``x[mxg-1]+x[mxg] = 2*V``) -- the precomputed dense factorization
      itself is value-independent (only depends on the OPERATOR's
      structure), so this works with a runtime-varying (e.g. Te-dependent)
      value with NO re-factorization needed.
    - ``"banded"``/``"chebyshev"``/``"variational"``/``"chebyshev_cg"``
      (all four built on ``energy_functional``'s operator): the value is
      passed directly as these functions' own ``dirichlet_value``
      parameter, which pins guard cells DIRECTLY to that value after
      solving (a different, but equally valid, convention for this
      discretization family -- confirmed the precomputed banded
      factorization is ALSO value-independent, same reasoning as dense).
    - ``"relax"``: NOT supported -- ``physics/relax_potential.py``'s own
      ``phi1`` state field uses a hardcoded Neumann(0) X-boundary
      condition, architecturally a different kind of boundary treatment
      than a Dirichlet VALUE at the solved elliptic equation's boundary
      (there is no elliptic solve at all for this method -- see that
      module's own docstring). Passing a nonzero value here has no effect
      when ``method="relax"``.
    """
    b = Vort * geometry.Bxy**2 / average_atomic_mass
    mxg, nx = geometry.mxg, Vort.shape[0]
    ix = jnp.arange(nx)[:, None, None]
    # "dense"-family convention: row mxg-1/nx-mxg hold the boundary VALUE
    # (x[mxg-1]+x[mxg] = 2*V, interpolate_sheath_o1-style); the paired
    # "copy" row (mxg-2/nx-mxg+1) always stays 0 regardless of V, per
    # apply_laplacian's own structure -- see this function's own docstring.
    inner_value_row = ix == mxg - 1
    inner_copy_row = ix == mxg - 2
    outer_value_row = ix == nx - mxg
    outer_copy_row = ix == nx - mxg + 1
    b = jnp.where(inner_value_row, 2.0 * dirichlet_value_inner, b)
    b = jnp.where(outer_value_row, 2.0 * dirichlet_value_outer, b)
    b = jnp.where(inner_copy_row | outer_copy_row, 0.0, b)

    # "energy_functional"-family convention: dirichlet_value is pinned
    # DIRECTLY at every guard-cell row (both mxg-1/mxg-2 on the inner
    # side, nx-mxg/nx-mxg+1 on the outer) -- see this function's own
    # docstring for why this differs from the dense-family convention
    # above, and why both are equally valid for their own discretization.
    inner_rows = ix < mxg
    outer_rows = ix >= nx - mxg
    dirichlet_value_full = jnp.where(
        inner_rows, dirichlet_value_inner, jnp.where(outer_rows, dirichlet_value_outer, 0.0)
    )
    dirichlet_value_full = jnp.broadcast_to(dirichlet_value_full, Vort.shape)

    if method == "variational":
        C = average_atomic_mass / geometry.Bxy**2
        cg_kwargs = {k: v for k, v in gmres_kwargs.items() if k in ("tol", "atol", "maxiter")}
        phi_plus_pi = solve_laplacian_variational(
            Vort, C, geometry, x0=x0, diagonal=variational_diagonal,
            dirichlet_value=dirichlet_value_full, **cg_kwargs
        )
    elif method == "banded":
        C = average_atomic_mass / geometry.Bxy**2
        phi_plus_pi = solve_laplacian_variational_banded(
            Vort, banded_factorization, geometry=geometry, C=C, dirichlet_value=dirichlet_value_full,
        )
    elif method == "chebyshev":
        C = average_atomic_mass / geometry.Bxy**2
        phi_plus_pi, _ = solve_laplacian_variational_chebyshev_adaptive(
            Vort, C, geometry, x0=x0, tol=chebyshev_tol, atol=chebyshev_atol,
            chunk_degree=chebyshev_chunk_degree, max_degree=chebyshev_max_degree,
            lambda_min=chebyshev_lambda_min, lambda_max=chebyshev_lambda_max,
            dirichlet_value=dirichlet_value_full,
        )
    elif method == "chebyshev_cg":
        C = average_atomic_mass / geometry.Bxy**2
        cg_kwargs = {k: v for k, v in gmres_kwargs.items() if k in ("tol", "atol", "maxiter")}
        phi_plus_pi = solve_laplacian_variational(
            Vort, C, geometry, x0=x0, preconditioner=chebyshev_cg_preconditioner,
            dirichlet_value=dirichlet_value_full, **cg_kwargs
        )
    elif method == "dense_preconditioned":
        C = average_atomic_mass / geometry.Bxy**2
        coeffs = build_laplacian_coeffs(geometry, C, all_terms=True, nonuniform=True)
        phi_plus_pi = solve_laplacian_dense_preconditioned(
            b, coeffs, geometry, C,
            lambda_min=chebyshev_lambda_min, lambda_max=chebyshev_lambda_max,
            precond_degree=dense_preconditioned_degree, x0=x0, **gmres_kwargs,
        )
    elif method == "dense_fixed_krylov":
        C = average_atomic_mass / geometry.Bxy**2
        coeffs = build_laplacian_coeffs(geometry, C, all_terms=True, nonuniform=True)
        x0_krylov = x0
        if x0_krylov is None:
            x0_krylov, _ = solve_laplacian_variational_chebyshev_adaptive(
                Vort, C, geometry, tol=chebyshev_tol, atol=chebyshev_atol,
                chunk_degree=chebyshev_chunk_degree, max_degree=chebyshev_max_degree,
                lambda_min=chebyshev_lambda_min, lambda_max=chebyshev_lambda_max,
            )
        phi_plus_pi = solve_laplacian_dense_fixed_krylov(
            b, coeffs, geometry, C,
            lambda_min=chebyshev_lambda_min, lambda_max=chebyshev_lambda_max,
            precond_degree=dense_fixed_krylov_degree, krylov_dim=dense_fixed_krylov_dim,
            x0=x0_krylov,
        )
    elif factorization is not None:
        phi_plus_pi = apply_laplacian_factorization(b, factorization)
    else:
        C = average_atomic_mass / geometry.Bxy**2
        coeffs = build_laplacian_coeffs(geometry, C, all_terms=True, nonuniform=True)
        phi_plus_pi = solve_laplacian_per_plane(b, coeffs, geometry, x0=x0, **gmres_kwargs)
    return phi_plus_pi - pi_hat_field


def diamagnetic_vort_source(P: jnp.ndarray, geometry: Geometry) -> jnp.ndarray:
    """``DivJdia_species`` -- this species' own contribution to
    ``ddt(Vort)``. Caller sums over charged species with pressure set."""
    bracket_factor = jnp.sqrt(geometry.g_22) / (geometry.J * geometry.Bxy)
    logB = jnp.log(geometry.Bxy)
    return 2.0 * arakawa_bracket(logB, P, geometry.dx, geometry.dz) * bracket_factor


def diamagnetic_energy_source(
    P: jnp.ndarray,
    divjdia_species: jnp.ndarray,
    phi: jnp.ndarray,
    geometry: Geometry,
    diamagnetic_polarisation: bool = True,
) -> jnp.ndarray:
    """The ``energy_source`` correction ``vorticity.cxx`` writes for this
    species from its diamagnetic term -- correctly read back by
    ``EvolvePressure::finally()`` within the same ``rhs()`` call (this
    write happens inside ``Vorticity::transform()``, which -- per
    ``component_scheduler.cxx`` -- fully completes, for every component,
    before any component's ``finally()`` runs). Separate from, and
    additive with, ``physics/drifts.py::diamagnetic_drift_sources``'s own
    energy_source.

    Uses ``bracket_std``, not ``arakawa_bracket``: ``vorticity.cxx`` calls
    ``bracket(logB, phi)`` here with no explicit ``BRACKET_METHOD`` (unlike
    the adjacent ``DivJdia_species`` term, which explicitly requests
    ``BRACKET_ARAKAWA``), so this term uses BOUT-dev's default
    (``BRACKET_STD``) discretization instead -- see ``bracket_std``'s own
    docstring, in particular the first-order-upwind ``VDDX``/``VDDZ``
    combination it uses internally.

    Invariant: BOUT-dev's ``bracket(f, g)`` (default ``BRACKET_STD`` case)
    already returns ``bracket_factor * bracket_std(f, g)`` internally (via
    ``b0xGrad_dot_Grad``'s own ``/(J*sqrt(g_22))`` combined with
    ``bracket()``'s own outer ``/Bxy``) -- and ``vorticity.cxx``'s source
    line (``subtract(species["energy_source"], P * 2.0 * bracket(logB,
    phi) * bracket_factor)``) applies an *additional* explicit
    ``bracket_factor`` on top, so the real, total scaling on this term is
    ``bracket_factor**2``, not ``bracket_factor`` once. Applying it only
    once here would make this term orders of magnitude too large on a
    curved grid (invisible on a flat grid, where this whole term is
    negligible anyway).
    """
    bracket_factor = jnp.sqrt(geometry.g_22) / (geometry.J * geometry.Bxy)
    logB = jnp.log(geometry.Bxy)
    energy_source = -P * 2.0 * bracket_std(logB, phi, geometry.dx, geometry.dz) * bracket_factor**2
    if diamagnetic_polarisation:
        energy_source = energy_source + P * divjdia_species
    return energy_source


def exb_advection_vort(Vort: jnp.ndarray, phi: jnp.ndarray, geometry: Geometry) -> jnp.ndarray:
    """``ddt(Vort)`` contribution from ExB advection of vorticity itself
    (``exb_advection=true``, ``exb_advection_simplified=true`` defaults) --
    the same FCI bracket collapse as species ExB advection, just with
    ``Vort`` as the advected field."""
    return exb_advection_term(Vort, phi, geometry)


def parallel_current_vort_source(
    charges_N_V: list[tuple[float, jnp.ndarray, jnp.ndarray]],
    geometry: Geometry,
    transform: FCITransform,
) -> jnp.ndarray:
    """``Div_par(jpar)``, ``jpar = sum_charged_species (Z/A)*NV`` --
    ``charges_N_V`` is a list of ``(charge, N, V)`` triples (AA already
    divided out, since ``charge/AA * NV = charge/AA * AA*N*V = charge*N*V``).

    Invariant: the ``NV`` hermes-3's ``Vorticity::finally()`` actually
    reads from ``species["momentum"]`` is not the solver's raw evolved
    NV -- it's ``EvolveMomentum::transform()``'s reconstructed
    ``NV = AA * N * V``, built from ``N`` = the already density-floored
    state density (``evolve_density.cxx``: ``set(species["density"],
    floor(N, 0.0))``) and ``V = NV_solver / (AA*Nlim)``. BOUT-dev's
    ``floor(f, 0.0)`` floors the field's own already-computed parallel
    slices directly -- it does not re-interpolate an already-floored
    centre field. FCI-interpolating the solver's raw NV directly (instead
    of floor-then-interpolate N, interpolate V separately, then multiply
    the slices) does not give the same result: Hermite interpolation
    isn't distributive over products, and only the N-slice gets floored,
    not the raw NV-slice. Reconstructing ``NV``'s slices the same way
    hermes-3 does -- floor(interpolate(N)), interpolate(V), then
    multiply -- matches machine precision; interpolating the product
    directly does not.
    """
    jpar = 0.0
    jpar_up = 0.0
    jpar_down = 0.0
    for charge, N, V in charges_N_V:
        # hermes-3's species["density"] is itself `floor(N, 0.0)` (evolve_density.cxx)
        # -- floor the centre the same way before reconstructing NV = AA*N*V.
        N_floor = jnp.maximum(N, 0.0)
        jpar = jpar + charge * N_floor * V

        N_up = jnp.maximum(yup(N, transform), 0.0)
        N_down = jnp.maximum(ydown(N, transform), 0.0)
        V_up, V_down = yup(V, transform), ydown(V, transform)

        jpar_up = jpar_up + charge * N_up * V_up
        jpar_down = jpar_down + charge * N_down * V_down
    # g_22/J *at* the field-line landing point -- see evolve_pressure.py's
    # identical handling for why these must be trusted from the grid file
    # when available, not obtained by FCI-interpolating the base-plane
    # g_22/J.
    if geometry.g_22_up is not None:
        J_up, J_down = geometry.J_up, geometry.J_down
        g22_up, g22_down = geometry.g_22_up, geometry.g_22_down
    else:
        J_up, J_down = yup(geometry.J, transform), ydown(geometry.J, transform)
        g22_up, g22_down = yup(geometry.g_22, transform), ydown(geometry.g_22, transform)
    return div_par_single(jpar_up, jpar_down, J_up, J_down, g22_up, g22_down, geometry.dy, geometry.J)
