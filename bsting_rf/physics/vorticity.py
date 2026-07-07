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
     added to ``ddt(Vort)``; the species' own ``energy_source`` gets
     ``+P*DivJdia_species`` (only if ``diamagnetic_polarisation``, the real
     default) ``- P*2*bracket(logB, phi)*bracket_factor`` (unconditional).
     This is a genuinely different bracket term from
     ``physics/drifts.py::diamagnetic_drift_sources`` (which uses
     ``T*X/charge``, not plain ``P``) -- both are real, separate,
     simultaneously-active pieces of hermes-3's diamagnetic physics, one
     closing the species transport equations, the other closing the
     vorticity/current-continuity equation and its energy balance.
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
from bsting_rf.operators.laplacian import build_laplacian_coeffs, solve_laplacian
from bsting_rf.operators.parallel import div_par_single
from bsting_rf.operators.perpendicular import arakawa_bracket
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
    **gmres_kwargs,
) -> jnp.ndarray:
    """Returns phi. ``pi_hat_field`` is ``pi_hat(...)``'s output, or 0.0 if
    ``diamagnetic_polarisation`` is off."""
    C = average_atomic_mass / geometry.Bxy**2
    coeffs = build_laplacian_coeffs(geometry, C, all_terms=True, nonuniform=True)

    b = Vort * geometry.Bxy**2 / average_atomic_mass
    mxg, nx = geometry.mxg, Vort.shape[0]
    ix = jnp.arange(nx)[:, None, None]
    boundary_rows = (ix == mxg - 1) | (ix == mxg - 2) | (ix == nx - mxg) | (ix == nx - mxg + 1)
    b = jnp.where(boundary_rows, 0.0, b)

    phi_plus_pi = solve_laplacian(b, coeffs, geometry, x0=x0, **gmres_kwargs)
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
    """This species' own ``energy_source`` correction from vorticity's
    diamagnetic term -- separate from, and additive with,
    ``physics/drifts.py::diamagnetic_drift_sources``'s own energy_source."""
    bracket_factor = jnp.sqrt(geometry.g_22) / (geometry.J * geometry.Bxy)
    logB = jnp.log(geometry.Bxy)
    energy_source = -P * 2.0 * arakawa_bracket(logB, phi, geometry.dx, geometry.dz) * bracket_factor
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
    charges_and_NV_over_AA: list[tuple[float, jnp.ndarray]],
    geometry: Geometry,
    transform: FCITransform,
) -> jnp.ndarray:
    """``Div_par(jpar)``, ``jpar = sum_charged_species (Z/A)*NV`` --
    ``charges_and_NV_over_AA`` is a list of ``(charge, NV/AA)`` pairs (AA
    already divided out by the caller, since only the ratio matters)."""
    jpar = 0.0
    for charge, NV_over_AA in charges_and_NV_over_AA:
        jpar = jpar + charge * NV_over_AA

    jpar_up, jpar_down = yup(jpar, transform), ydown(jpar, transform)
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
