"""Parallel pressure/energy equation, ported from hermes-3's
evolve_pressure.cxx -- group-2 scope: no ExB/phi terms (needs vorticity, not
ported yet), no electromagnetic (Apar_flutter) terms, no hyper-diffusion/
low-density-diffusion/numerical-viscous-heating (all off by default in the
C++ source too), no adaptive/time-dependent source (energy_source is a plain
external input, mirroring evolve_momentum's momentum_source).

Confirmed from evolve_pressure.cxx: when ``state["fields"]["phi"]`` isn't
set (or the species is uncharged), the ExB block reduces to ``ddt(P) = 0.0``
(the else branch), leaving:

    ddt(P) = -Div_par_mod(P, V, fastest_wave)
             - (2/3) * Pfloor * Div_par(V)              [p_div_v form]
             + (2/3) * Div_par_K_Grad_par_mod(kappa_par, T)  [if thermal_conduction]
             + source + (2/3) * energy_source
             + N*T - P                                   [floor-consistency]

``source`` and ``energy_source`` are genuinely different physical
quantities, both real inputs in the C++ (confirmed from source -- easy to
conflate, and this port did exactly that until a collisions-component
cross-check caught it): ``source`` is already a pressure-rate (what
``[Ph+] source = ...``/adaptive/MMS sources are, added to ``ddt(P)``
directly), while ``energy_source`` is a true energy-rate (what
``collisions``/``electron_force_balance``/etc. set on
``species["energy_source"]``) that only enters ``ddt(P)`` after the 2/3
energy-to-pressure conversion (``P = (2/3) E`` for a monatomic gas) --
confirmed from evolve_pressure.cxx: ``Sp = final_source; if
(energy_source set) Sp += (2./3)*energy_source; ddt(P) += Sp;``.

This module uses the ``p_div_v=true`` form deliberately, even though it is
NOT the C++ default (``p_div_v`` itself defaults false) -- every one of
hermes-3's own FCI integrated tests (1D-pressure-fci, 1D-conduction-fci,
1D-fluid-fci, ...) explicitly sets ``p_div_v = true``, i.e. it's the form
the reference implementation's own authors actually validate for FCI. The
alternative (``v * Grad_par(P)`` form) would have avoided needing
``operators/parallel.py::div_par_single`` (the single-argument
``Coordinates::Div_par``), but that operator turned out to have a clean,
fully-derivable formula (see its docstring), so there was no real
complexity trade-off to justify diverging from upstream's own validated
choice.

``kappa_par`` (parallel heat conduction coefficient) is a plain external
input; ``physics/rhs.py::_apply_thermal_conduction`` computes it from
``collision_frequency`` (``kappa_coefficient * Pfloor * tau / AA``).

``kappa_par_up``/``kappa_par_down`` exist as a general override mechanism,
the same shape as ``ion_viscosity.py``'s ``div_par_k_grad_par_mod`` calls
(needed there because ``eta/Bxy`` combines a fresh temporary with ``Bxy``,
a geometry field that carries real, meaningful precomputed parallel
slices that must not be rederived). **``kappa_par`` from collision physics
does NOT need this override** -- confirmed via direct hermes-3
instrumentation (comparing candidate interpolation strategies against
hermes-3's own ``kappa_par.yup()``/``.ydown()`` at a real grid point on a
genuinely curved grid): ``collision_frequency`` (and hence ``tau``) is
itself a fresh temporary with no precomputed parallel slices of its own,
so hermes-3's ``kappa_par.yup()`` is a plain, on-demand FCI interpolation
of the whole *combined* field -- exactly this function's naive fallback
when no override is given. Separately interpolating Pfloor/tau first (the
ion_viscosity-style fix, tried first here on the assumption it would
generalize) measurably did NOT match. Left as an override mechanism
(rather than removed) in case a future caller genuinely needs it, the way
``test_evolve_pressure_conduction_vs_hermes3.py``'s existing call site
(reading ``kappa_par`` directly off a hermes-3 dump, already carrying
whatever slices hermes-3 itself gave it) doesn't.
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_lite.fci.transform import FCITransform, ydown, yup
from bsting_lite.grid.geometry import Geometry
from bsting_lite.operators.finite_volume import FVGeometry, div_par_k_grad_par_mod, div_par_mod
from bsting_lite.operators.parallel import div_par_single
from bsting_lite.operators.perpendicular import div_perp_lap_fv_index


def evolve_pressure(
    N: jnp.ndarray,
    P: jnp.ndarray,
    V: jnp.ndarray,
    AA: float,
    geometry: Geometry,
    transform: FCITransform,
    fv_geometry: FVGeometry,
    kappa_par: jnp.ndarray | None = None,
    kappa_par_up: jnp.ndarray | None = None,
    kappa_par_down: jnp.ndarray | None = None,
    wave_speed: jnp.ndarray | None = None,
    source: jnp.ndarray | float = 0.0,
    energy_source: jnp.ndarray | float = 0.0,
    density_floor: float = 1e-5,
    dissipative: bool = False,
    low_n_diffuse_perp: bool = False,
    pressure_floor: float = 1e-5,
    low_p_diffuse_perp: bool = False,
    pressure_floor_relax_rate: float = 1.0,
    P_up_bndry: jnp.ndarray | None = None,
    P_down_bndry: jnp.ndarray | None = None,
    V_up_bndry: jnp.ndarray | None = None,
    V_down_bndry: jnp.ndarray | None = None,
    monotonic_thermal_conduction: bool = False,
) -> jnp.ndarray:
    """ddt(P) for a single species, no ExB/electromagnetic terms.

    ``P_up_bndry``/``P_down_bndry``/``V_up_bndry``/``V_down_bndry`` (task
    #136, 2026-07-18): the same ``sheath_boundary_parallel`` override
    mechanism ``evolve_momentum.py`` uses (its own module docstring has the
    full derivation) -- real hermes-3's ``sheath_boundary_parallel.cxx``
    ``setBoundary``s the electron/ion pressure guard cell via the exact same
    ``limitFree`` call as density (``Pe_next``/``Pi_next``), which this
    port's ``_apply_sheath_boundary``/``ion_boundary_values`` already
    compute (as ``overrides[species]["P_up_bndry"]`` etc.) but, until now,
    only ever wired into ``evolve_momentum``'s pressure-*gradient* term --
    never into this function's OWN ``ddt(P)`` (``div_par_mod``'s advection
    term uses ``P``/``V`` at the boundary too). Found via
    ``test_electron_matches_hermes3_at_boundary_with_vorticity``, whose
    pressure check was masked by an earlier momentum-tolerance failure until
    that was fixed. Gated on ``is_boundary_outer`` here (computed against
    the NATURAL, uncorrected ``yup``/``ydown`` value at inner-boundary
    points) rather than passed straight to ``div_par_mod``'s own (wider,
    ``is_boundary``-gated) override slot -- that generic slot is shared with
    ``neutral_mixed.py``'s own, differently-scoped wall boundary condition,
    which must not be restricted to outer-only.

    ``monotonic_thermal_conduction`` (task #214, default False = exact
    hermes-3 parity): see ``operators/finite_volume.py::
    div_par_k_grad_par_mod``'s and ``fci/interpolation.py::
    apply_fci_interp``'s docstrings for the full derivation -- ports
    BOUT-dev's own opt-in monotonic Hermite spline (normally selected via
    ``mesh:paralleltransform:xzinterpolation:type=monotonichermitespline``,
    global to a whole run) scoped instead to just this term's own
    ``kappa_par``/``T`` interpolation, since that's the one confirmed
    failure site (a floor-clamped-to-zero ``kappa_par`` kink making the
    plain spline overshoot to a wrong-signed value at a neighbouring point,
    corrupting the conduction flux's sign and self-reinforcing an already
    out-of-floor pressure into a hard divergence bsting_lite's own solver
    has no other defense against).
    """
    # jnp.abs(N): see physics/rhs.py::_build_working_species's own docstring.
    Nlim = jnp.maximum(jnp.abs(N), density_floor)
    Pfloor = jnp.maximum(P, 0.0)
    T = Pfloor / Nlim

    if wave_speed is None:
        wave_speed = jnp.sqrt(T / AA)

    V_up, V_down = yup(V, transform), ydown(V, transform)
    P_up_natural, P_down_natural = yup(P, transform), ydown(P, transform)

    f_up_bndry = f_down_bndry = v_up_bndry = v_down_bndry = None
    if P_up_bndry is not None:
        f_up_bndry = jnp.where(transform.forward.is_boundary_outer, P_up_bndry, P_up_natural)
    if P_down_bndry is not None:
        f_down_bndry = jnp.where(transform.backward.is_boundary_outer, P_down_bndry, P_down_natural)
    if V_up_bndry is not None:
        v_up_bndry = jnp.where(transform.forward.is_boundary_outer, V_up_bndry, V_up)
    if V_down_bndry is not None:
        v_down_bndry = jnp.where(transform.backward.is_boundary_outer, V_down_bndry, V_down)

    advection, _ = div_par_mod(
        P, V, wave_speed, transform, fv_geometry, dissipative=dissipative,
        f_up_bndry=f_up_bndry, f_down_bndry=f_down_bndry,
        v_up_bndry=v_up_bndry, v_down_bndry=v_down_bndry,
    )

    # g_22/J *at* the field-line landing point -- trusted from the grid
    # file when available (real hermes-3 never obtains these by FCI-
    # interpolating the base-plane g_22/J; see grid/gridfile.py::
    # load_parallel_metric_fields), falling back to that interpolation
    # (a lower-fidelity approximation, invisible only on shear-free grids)
    # when the grid file doesn't carry them. Found 2026-07-06: using the
    # interpolation unconditionally left a real ~6e-6/1.2e-6 residual in
    # ddt(P) on a genuinely curved grid -- see PARITY.md.
    if geometry.g_22_up is not None:
        J_up, J_down = geometry.J_up, geometry.J_down
        g22_up, g22_down = geometry.g_22_up, geometry.g_22_down
    else:
        J_up, J_down = yup(geometry.J, transform), ydown(geometry.J, transform)
        g22_up, g22_down = yup(geometry.g_22, transform), ydown(geometry.g_22, transform)
    # The p_div_v term's own Div_par(V) also reads V's guard cell -- which
    # real hermes-3 has already sheath-corrected (setBoundary on
    # electrons["velocity"]/ion velocity, same mechanism as P) by the time
    # evolve_pressure.cxx's finally() runs -- so this must use the same
    # corrected value as the advection term above, not the plain natural
    # V_up/V_down.
    V_up_wd = v_up_bndry if v_up_bndry is not None else V_up
    V_down_wd = v_down_bndry if v_down_bndry is not None else V_down
    work_done = div_par_single(V_up_wd, V_down_wd, J_up, J_down, g22_up, g22_down, geometry.dy, geometry.J)

    ddt_P = -advection - (2.0 / 3.0) * Pfloor * work_done

    if kappa_par is not None:
        conduction, _ = div_par_k_grad_par_mod(
            kappa_par, T, geometry.dy, transform, fv_geometry, bndry_flux=False,
            k_up=kappa_par_up, k_down=kappa_par_down,
            monotonic=monotonic_thermal_conduction,
        )
        ddt_P += (2.0 / 3.0) * conduction

    ddt_P += source + (2.0 / 3.0) * energy_source
    # evolve_pressure.cxx:530 "Term to force evolved P towards N*T ...
    # active when P < 0 or when N < density_floor" -- NOT always zero
    # despite T being derived from P/Nlim just above: algebraically
    # Nlim*T - P == Pfloor - P == max(P,0) - P, which is 0 when P >= 0
    # but equals -P (a positive restoring push back towards 0) exactly
    # when P < 0. A real, active floor term, not a no-op kept "for
    # exactness" (an earlier, incorrect comment here claimed the latter).
    # ``pressure_floor_relax_rate`` (task #190 experiment, default 1.0 =
    # exact hermes-3 behavior): a stronger-than-real-hermes3 multiplier on
    # this restoring term, tried as a pragmatic stabilizer against the
    # orthofix-grid electron-pressure runaway -- see PARITY.md. Real
    # hermes-3's own coefficient (implicitly 1.0) is a fixed, *linear*
    # restoring force (`-P` when P<0), easily overwhelmed by the much
    # larger (order 1e5-1e6) thermal-conduction term driving the runaway;
    # this lets that balance be tipped without touching kappa_par itself.
    ddt_P += pressure_floor_relax_rate * (Nlim * T - P)

    if low_n_diffuse_perp:
        # task #177: evolve_pressure.cxx:381-383 -- "Diffusion which kicks
        # in at very low density, in order to help prevent negative
        # density regions" (real hermes-3's own comment on the sibling
        # low_n_diffuse flag). Coefficient is density-driven (not
        # pressure-driven) even here, matching the C++ exactly: `floor(N,
        # 1e-3*density_floor)`, not Pfloor/pressure_floor.
        coeff = density_floor / jnp.maximum(N, 1e-3 * density_floor)
        ddt_P += div_perp_lap_fv_index(coeff, P, geometry)

    if low_p_diffuse_perp:
        # task #177 follow-up: evolve_pressure.cxx:390-393 -- same operator,
        # sibling flag, coefficient and target field both pressure-driven
        # (`floor(P, 1e-3*pressure_floor)`, applied to P itself).
        Plim = jnp.maximum(P, 1e-3 * pressure_floor)
        ddt_P += div_perp_lap_fv_index(pressure_floor / Plim, P, geometry)

    return ddt_P
