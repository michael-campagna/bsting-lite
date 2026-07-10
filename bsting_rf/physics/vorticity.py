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
   (default `flags=0` -- confirmed in operators/laplacian.py's own
   docstring/test), the guess/boundary-averaging machinery in the real
   vorticity.cxx has no effect here and is not replicated.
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

import jax.numpy as jnp

from bsting_rf.fci.transform import FCITransform, ydown, yup
from bsting_rf.grid.geometry import Geometry
from bsting_rf.operators.laplacian import (
    LaplacianFactorization,
    apply_laplacian_factorization,
    build_laplacian_coeffs,
    solve_laplacian_per_plane,
    solve_laplacian_variational,
)
from bsting_rf.operators.parallel import div_par_single
from bsting_rf.operators.perpendicular import arakawa_bracket, bracket_std
from bsting_rf.physics.drifts import exb_advection_term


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
    **gmres_kwargs,
) -> jnp.ndarray:
    """Returns phi. ``pi_hat_field`` is ``pi_hat(...)``'s output, or 0.0 if
    ``diamagnetic_polarisation`` is off.

    ``method`` (default ``"dense"``): which Laplacian-invert discretization
    to use for ``phi + pi_hat_field``'s equation:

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
      grid -- see PARITY.md's 2026-07-06 entry) iterative per-call solve
      when not given, e.g. for direct/standalone use.
    - ``"variational"``: the energy-functional/matrix-free-CG
      discretization (``operators/laplacian.py::solve_laplacian_
      variational``, task #55) -- a genuinely different (symmetric by
      construction) discretization of the same continuum equation.
      Expected to agree with ``"dense"`` to a few significant digits, not
      machine precision (see tests/parity/
      test_laplacian_variational_vs_dense.py). Has no large closed-over
      dense factorization at all, which is what actually fixes task #54's
      diffrax-tracing scaling problem -- ``factorization``/``gmres_kwargs``
      (restart) are ignored for this method; pass ``tol``/``atol``/
      ``maxiter`` (CG's own) via ``gmres_kwargs`` instead.
    """
    b = Vort * geometry.Bxy**2 / average_atomic_mass
    mxg, nx = geometry.mxg, Vort.shape[0]
    ix = jnp.arange(nx)[:, None, None]
    boundary_rows = (ix == mxg - 1) | (ix == mxg - 2) | (ix == nx - mxg) | (ix == nx - mxg + 1)
    b = jnp.where(boundary_rows, 0.0, b)

    if method == "variational":
        C = average_atomic_mass / geometry.Bxy**2
        cg_kwargs = {k: v for k, v in gmres_kwargs.items() if k in ("tol", "atol", "maxiter")}
        phi_plus_pi = solve_laplacian_variational(Vort, C, geometry, x0=x0, **cg_kwargs)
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
    species from its diamagnetic term -- confirmed via C++ instrumentation
    (including a call-counter probe) that this *is* correctly read back by
    ``EvolvePressure::finally()`` within the same ``rhs()`` call (this
    write happens inside ``Vorticity::transform()``, which -- per
    ``component_scheduler.cxx`` -- fully completes, for every component,
    before any component's ``finally()`` runs; there is no ordering
    subtlety here after all, despite an earlier, wrong write-up in this
    docstring/PARITY.md blaming ComponentScheduler ordering). Separate
    from, and additive with, ``physics/drifts.py::
    diamagnetic_drift_sources``'s own energy_source.

    Uses ``bracket_std``, not ``arakawa_bracket``: ``vorticity.cxx`` calls
    ``bracket(logB, phi)`` here with *no* explicit ``BRACKET_METHOD``
    (unlike the adjacent ``DivJdia_species`` term, which explicitly
    requests ``BRACKET_ARAKAWA``), so this term uses BOUT-dev's *default*
    (``BRACKET_STD``) discretization instead -- see ``bracket_std``'s own
    docstring, in particular the first-order-upwind ``VDDX``/``VDDZ``
    combination it uses internally (found 2026-07-07 -- an earlier central-
    difference version of ``bracket_std`` was wrong here).

    **The real bug, found 2026-07-07 by directly instrumenting both the
    write (``vorticity.cxx``) and read (``evolve_pressure.cxx``) sides**:
    ``vorticity.cxx``'s source line is
    ``subtract(species["energy_source"], P * 2.0 * bracket(logB, phi) *
    bracket_factor)`` -- but BOUT-dev's ``bracket(f, g)`` (default
    ``BRACKET_STD`` case) *already* returns ``bracket_factor *
    bracket_std(f, g)`` internally (via ``b0xGrad_dot_Grad``'s own
    ``/(J*sqrt(g_22))`` combined with ``bracket()``'s own outer ``/Bxy``).
    So this source line's *explicit* extra ``* bracket_factor`` means the
    real, total scaling on this term is ``bracket_factor**2``, not
    ``bracket_factor`` -- confirmed numerically to ~1e-5 relative by
    reconstructing hermes-3's own internal ``energy_source`` value from
    separately-instrumented ``P``, ``DivJdia_species``, and
    ``bracket(logB,phi)`` prints. An earlier version of this function
    applied ``bracket_factor`` only once, making this term ~``1/
    bracket_factor`` (~1e7) times too large -- invisible on every flat grid
    (where this whole term is negligible anyway) and, on this curved grid,
    large enough that an earlier, wrong fix (removing this term from
    ``rhs.py`` entirely) happened to bring the test within tolerance for
    the wrong reason. See PARITY.md's 2026-07-07 entry (corrected) for the
    full debugging trail, including the wrong ComponentScheduler-ordering
    explanation that preceded finding this.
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

    **Found 2026-07-07** by direct hermes-3 instrumentation (write/read
    debug prints in ``evolve_density.cxx``/``evolve_momentum.cxx``): the
    ``NV`` hermes-3's ``Vorticity::finally()`` actually reads from
    ``species["momentum"]`` is *not* the solver's raw evolved NV -- it's
    ``EvolveMomentum::transform()``'s reconstructed ``NV = AA * N * V``
    (``evolve_momentum.cxx`` line ~140), built from ``N`` = the *already
    density-floored* state density (``evolve_density.cxx``:
    ``set(species["density"], floor(N, 0.0))``) and ``V = NV_solver /
    (AA*Nlim)``. Crucially, BOUT-dev's ``floor(f, 0.0)`` (``field.hxx``)
    floors the field's *own already-computed parallel slices* directly
    (``result.ydown(i)[d] < f -> f``) -- it does NOT re-interpolate an
    already-floored centre field. Confirmed by instrumenting
    ``evolve_density.cxx`` at a specific grid point: the *raw* FCI-
    interpolated ``N.ydown()`` was ``-1.012...`` (a small, physically
    unsurprising Hermite-spline undershoot near a low-density region) and
    hermes-3's ``floor()`` clips this to exactly ``0.0`` -- then that exact
    zero propagates through ``NV = AA*N*V``'s parallel-slice product
    (BOUT-dev's ``Field3D operator*`` computes ``result.ydown(i) =
    lhs.ydown(i) * rhs.ydown(i)`` when both operands have slices), giving
    ``NV.ydown()`` *exactly* ``0.0`` at that point.

    A prior version of this function FCI-interpolated the solver's raw NV
    directly (``yup(jpar, transform)``/``ydown(...)``) -- i.e. "interpolate
    the product" instead of "floor-then-interpolate N, interpolate V
    separately, then multiply the slices". These do not commute (Hermite
    interpolation isn't distributive over products, and only the *N*-slice
    gets floored, not the raw NV-slice), which was the actual source of the
    ~1e-6 relative ``ddt(Vort)`` residual this docstring's history records
    (an earlier ~1.2e-6 relative discrepancy at 525/29133 masked points,
    traced through an exact-zero ``NV.ydown()`` mismatch). Reconstructing
    ``NV``'s slices the same way hermes-3 does -- floor(interpolate(N)),
    interpolate(V), then multiply -- matches machine precision.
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
    # identical fix (2026-07-06) for why these must be trusted from the
    # grid file when available, not obtained by FCI-interpolating the
    # base-plane g_22/J.
    if geometry.g_22_up is not None:
        J_up, J_down = geometry.J_up, geometry.J_down
        g22_up, g22_down = geometry.g_22_up, geometry.g_22_down
    else:
        J_up, J_down = yup(geometry.J, transform), ydown(geometry.J, transform)
        g22_up, g22_down = yup(geometry.g_22, transform), ydown(geometry.g_22, transform)
    return div_par_single(jpar_up, jpar_down, J_up, J_down, g22_up, g22_down, geometry.dy, geometry.J)
