"""Neutral species (density+momentum+pressure combined), ported from
hermes-3's neutral_mixed.cxx. Unlike ions/electrons (evolve_density +
evolve_momentum + evolve_pressure, composed from outside by rhs.py),
hermes-3 implements a neutral species as one self-contained component, and
this module mirrors that directly rather than trying to force-fit it onto
the ion/electron functions.

Group-2 minimal scope, matching every default-*off* option in the C++:
no flux_limit/diffusion_limit, no freeze_low_density, no low-density/
low-temperature source terms, no preconditioning.
``use_finite_difference`` (real default ``False``): when ``False``,
perpendicular diffusion uses the same ``div_a_grad_perp_fv``/``dagp_fv``
operator ``anomalous_diffusion_3d`` already uses, but driven by
``log(Pnlim)`` (a combined density+temperature-gradient closure: ``V_perp =
-Dnn*(Grad_perp(Nn)/Nn + Grad_perp(Tn)/Tn) = -Dnn*Grad_perp(log(Pnlim))``)
rather than raw N/T independently -- a genuinely different closure from
anomalous_diffusion_3d's, not a simplification of it. When ``True`` (task
#151, 2026-07-17), every one of the four dagp-based perpendicular terms
below (density/pressure/conduction/momentum/viscosity) switches uniformly
to ``operators/perpendicular.py::div_a_grad_perp_curv`` instead -- same
operator, same flag semantics as ``anomalous_diffusion_3d.py``'s own
``use_finite_difference``.

``evolve_momentum`` (real default ``True``) and ``isMMS`` (real default
``False``), also added task #151/#152, 2026-07-17: when ``evolve_momentum=
False``, the parallel-advection-driven parts of ``ddt(N)``/``ddt(P)``
vanish entirely and ``ddt(NV)=0`` (matching the C++'s own
``if (evolve_momentum) {...} else {ddt(Nn)=0.0}`` gate around all three
equations' advection terms -- perpendicular diffusion/conduction/sources
still apply regardless). ``isMMS=True`` swaps the parallel-advection
discretization from the flux-limited/dissipative ``Div_par_mod``/
``Div_par_fvv`` to the plain analytic ``Div_par(N*V)``/``Div_par(P*V)``/
``Div_par(NV*V)`` (via ``operators/parallel.py::div_par_single`` on the
product field itself, computed via yup/ydown of the *product*, not
separately-interpolated factors -- exactly the same pattern already
established in ``evolve_momentum.py``'s own ``isMMS`` branch) and skips
this species' own wall-boundary override entirely (matching the C++'s
``if (!isMMS && parallel_dirichlet) {...}`` gate) -- an MMS run's own
manufactured y-boundary values come from ``bndry_par_all=`` instead (not
yet ported; see ``PARITY.md``'s neutral_mixed row for what this currently
covers). ``isMMS`` is a no-op whenever ``evolve_momentum=False`` (nothing
left for it to gate).

``neutral_conduction``/``neutral_viscosity`` (added 2026-07-13, task #122;
both real-C++-default *off*, opt-in here via the same-named keyword
arguments): parallel + perpendicular heat conduction/viscosity for the
neutral fluid, using ``kappa_n = (5/2)*Dnn*Nlim`` and ``eta_n =
AA*(2/5)*kappa_n`` (the same ``Dnn``/``Nlim`` already computed above for
the core transport, not a separate coefficient) -- confirmed from
``neutral_mixed.cxx:357-369,444-461,499-524``. Parallel piece reuses
``operators/finite_volume.py::div_par_k_grad_par_mod`` (the same operator
``evolve_pressure.py``'s own already-validated ``thermal_conduction`` and
``ion_viscosity.py``/``electron_viscosity.py`` use), combined *naively*
(no separately-interpolated-factor override needed): unlike
``ion_viscosity.py``'s ``eta/Bxy`` case, both ``kappa_n``/``eta_n`` and
``T``/``V`` here are fresh temporaries built fully within this same
function call, with no precomputed parallel slices of their own to
propagate incorrectly -- same reasoning as
``physics/rhs.py::_apply_thermal_conduction``'s own ``kappa_par``. Real
C++'s viscosity term also adds a `-(2/3)*V*viscosity_source` correction to
``ddt(Pn)`` (NOT a true viscous-heating term -- the C++'s own comment
flags this as "not (yet) balanced by a viscous heating term", replicated
as a quirk of the real binary, not "fixed").

Confirmed from source, two things that differ from the ion/electron
``evolve_*`` functions:

- the pressure equation uses the "v*Grad(p)" form
  (``-(5/3)*Div_par_mod(P,V) + (2/3)*V*Grad_par(P)``) unconditionally --
  neutral_mixed.cxx has no ``p_div_v`` option at all, unlike
  evolve_pressure.cxx.
- ``lax_flux`` defaults true, using this species' **own local** sound speed
  ``sqrt((5/3)*Tnlim/AA)`` as the wave_speed for its own Div_par_mod/
  Div_par_fvv calls -- not the global ``sound_speed`` component's
  collective ``fastest_wave``. No cross-species dependency for this term.
- ``dissipative`` defaults true as a *documented option*, but never actually
  reaches Div_par_mod's real ``dissipative`` parameter: both call sites pass
  the option value into Div_par_mod's ``fixflux`` slot by positional-
  argument mistake (``Div_par_mod(Nn, Vn, sound_speed, flow, dissipative,
  false)`` for density, ``Div_par_mod(Pn, Vn, sound_speed, flow,
  dissipative)`` for pressure -- in both cases the real ``dissipative``
  parameter, one slot further along, is left at its own default/explicit
  ``false``). ``fixflux`` is unused by the FCI branch anyway, so in
  practice neutral_mixed's own parallel advection is *never* dissipative,
  confirmed empirically (matching hermes-3 to ~1e-9 required using
  ``dissipative=False`` here, not True) -- replicated as a quirk of the
  real binary, not "fixed".

Wall parallel boundary (``parallel_dirichlet=true``, the default) is a
plain reflecting wall -- structurally much simpler than the ion
``sheath_boundary_parallel`` Bohm condition, and self-contained (needs only
this species' own N/T/P/V, no coupling to other species at all). Traced
directly from ``parallel_boundary_region.hxx``'s stencil formulas for
single-step (length()=0.5) slices, the same way ``sheath_boundary_parallel.
py`` was. **Outer-x only, like ``sheath_boundary_parallel`` (corrected task
#184, 2026-07-29)**: ``neutral_mixed.cxx:32``'s ``yboundary.init(options)``
uses the same ``YBoundary`` class (``bout/yboundary_regions.hxx``) as
``sheath_boundary_parallel.cxx``, whose ``inner_x`` option defaults
``false`` and is never set by any real example's species section (``[h]``
etc.) -- confirmed from source. An earlier version of this port (task #180)
assumed the wall BC applies at every ``is_boundary`` point, inner and
outer alike; that was an unverified guess, wrong, and produced a ~1e9-scale
``ddt(NVh)`` mismatch against real hermes-3 at the INNER boundary (x=2)
specifically, since real hermes-3 never applies this override there at
all. Gated on ``is_boundary_outer``/``double_outer`` now, matching
``sheath_boundary_parallel``'s own convention exactly:

    N_next = 2*N_this - N_prev          (dirichlet_o2 + extrapolate_sheath_o2)
    P_next = P_this                     (neumann_o1, value=0: zero-gradient)
    V_next = -V_this, NV_next = -NV_this (dirichlet_o2, value=0: no flow into wall)

(``T``'s own boundary condition, ``neumann_o2`` giving ``T_next = T_prev``,
is not replicated here -- ``neutral_conduction``'s parallel piece uses
``bndry_flux=False`` (see below), which zeroes the boundary-face flux
entirely regardless of any override value, matching evolve_pressure.py's
own already-validated ``thermal_conduction`` precedent, which similarly
sets no ``T`` boundary override.)
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_lite.fci.transform import FCITransform, ydown, yup
from bsting_lite.grid.geometry import Geometry
from bsting_lite.operators.finite_volume import FVGeometry, div_par_k_grad_par_mod, div_par_mod
from bsting_lite.operators.parallel import div_par_fvv, div_par_single, grad_par
from bsting_lite.operators.perpendicular import div_a_grad_perp_curv, div_a_grad_perp_fv
from bsting_lite.physics.sheath_boundary_parallel import dirichlet_o2, extrapolate_sheath_o2


def neutral_wall_boundary_values(
    N_this: jnp.ndarray, N_prev: jnp.ndarray, V_this: jnp.ndarray, P_this: jnp.ndarray,
    valid: jnp.ndarray | bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """The guard ("_next") values neutral_mixed.cxx's wall boundary writes
    for N/P/V (and NV, identical formula to V) -- see module docstring.

    ``valid`` (task #180, scope corrected task #184): threaded into
    ``extrapolate_sheath_o2`` -- see that function's own docstring for the
    ``valid()==0`` double-boundary fallback this guards against, previously
    missing here entirely (this was the one caller of ``extrapolate_sheath_
    o2`` that task #179 didn't touch, since that investigation was scoped
    to the ion/electron sheath boundary specifically). The caller now
    passes ``double_outer`` (outer-x only), not the general "any double
    boundary" mask task #180 originally used -- see the module docstring's
    task #184 note for why the outer-only restriction applies here too."""
    N_next = dirichlet_o2(N_this, extrapolate_sheath_o2(N_this, N_prev, valid))
    P_next = P_this
    V_next = dirichlet_o2(V_this, 0.0)
    return N_next, P_next, V_next


def neutral_mixed(
    N: jnp.ndarray,
    NV: jnp.ndarray,
    P: jnp.ndarray,
    AA: float,
    geometry: Geometry,
    transform: FCITransform,
    fv_geometry: FVGeometry,
    dagp_fv_factors: dict[str, jnp.ndarray] | None,
    source: jnp.ndarray | float = 0.0,
    density_source: jnp.ndarray | float = 0.0,
    momentum_source: jnp.ndarray | float = 0.0,
    pressure_source: jnp.ndarray | float = 0.0,
    energy_source: jnp.ndarray | float = 0.0,
    density_floor: float = 1e-8,
    temperature_floor_eV_normalized: float = 0.02,
    collision_frequency: jnp.ndarray | None = None,
    neutral_lmax: float = 0.1,
    neutral_conduction: bool = False,
    neutral_viscosity: bool = False,
    use_finite_difference: bool = False,
    evolve_momentum: bool = True,
    isMMS: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Returns (ddt(N), ddt(NV), ddt(P)).

    ``source``/``pressure_source`` are this species' own external inputs
    (hermes-3's constructor-level ``[N<name>]``/``[P<name>] source``
    options, added directly); ``density_source``/``momentum_source``/
    ``energy_source`` are cross-component accumulators (e.g. from
    collisions) -- ``energy_source`` gets the same 2/3 energy-to-pressure
    conversion as evolve_pressure.py's parameter of the same name.

    ``temperature_floor_eV_normalized`` is hermes-3's default 0.1 eV
    pre-divided by Tnorm=5 (this project's validation runs' own
    normalization) -- pass the correct value for a different Tnorm.
    ``neutral_lmax`` is already normalized (real hermes-3 default is
    0.1 m / rho_s0). ``dagp_fv_factors`` is only needed when
    ``use_finite_difference=False`` (may be ``None`` otherwise, matching
    ``anomalous_diffusion_3d``'s own convention) -- see module docstring
    for ``use_finite_difference``/``evolve_momentum``/``isMMS``.
    """
    # jnp.abs(N)/floor(P,0.0): see physics/rhs.py::_build_working_species's
    # own docstring (same guard-cell-overshoot class of issue).
    Nlim = jnp.maximum(jnp.abs(N), density_floor)
    V = NV / (AA * Nlim)
    T = jnp.maximum(P, 0.0) / Nlim
    Plim = jnp.maximum(P, density_floor * temperature_floor_eV_normalized)

    Tlim = jnp.maximum(T, temperature_floor_eV_normalized)
    Rnn = jnp.sqrt(Tlim / AA) / neutral_lmax
    if collision_frequency is not None:
        Dnn = (Tlim / AA) / (collision_frequency + Rnn)
    else:
        Dnn = (Tlim / AA) / Rnn
    Dnn = jnp.maximum(Dnn, 1e-10)

    DnnNn = Dnn * Nlim
    DnnPn = Dnn * Plim
    DnnNVn = Dnn * Nlim * V
    logPlim = jnp.log(Plim)

    # kappa_n = (5/2)*Dnn*Nlim, eta_n = AA*(2/5)*kappa_n -- see module
    # docstring. Only used by neutral_conduction/neutral_viscosity below.
    kappa_n = (5.0 / 2.0) * DnnNn
    eta_n = AA * (2.0 / 5.0) * kappa_n

    sound_speed_n = jnp.sqrt(Tlim * (5.0 / 3.0) / AA)

    def dagp(a: jnp.ndarray, f: jnp.ndarray) -> jnp.ndarray:
        if use_finite_difference:
            return div_a_grad_perp_curv(a, f, geometry)
        return div_a_grad_perp_fv(
            a, f, dagp_fv_factors["XX"], dagp_fv_factors["XZ"],
            dagp_fv_factors["ZX"], dagp_fv_factors["ZZ"], dagp_fv_factors["volume"], upwind=False,
        )

    density_perp = dagp(DnnNn, logPlim)
    pressure_perp = dagp(DnnPn, logPlim)

    if evolve_momentum:
        N_up, N_down = yup(N, transform), ydown(N, transform)
        V_up, V_down = yup(V, transform), ydown(V, transform)
        P_up, P_down = yup(P, transform), ydown(P, transform)

        if isMMS:
            # Real neutral_mixed.cxx: `if (isMMS) { ddt(Nn) = -Div_par(Nn *
            # Vn); ... ddt(Pn) = -(5/3)*Div_par(Pn*Vn); ... ddt(NVn) =
            # -Div_par(NVn*Vn); }` -- the plain analytic Div_par of the
            # PRODUCT field (yup/ydown of N*V etc. as a whole, not
            # separately-interpolated factors), same pattern as
            # evolve_momentum.py's own isMMS branch. No species-specific
            # wall-boundary override at all (matches the C++'s `if (!isMMS
            # && parallel_dirichlet)` gate around that whole block).
            if geometry.g_22_up is not None:
                J_up, J_down = geometry.J_up, geometry.J_down
                g22_up, g22_down = geometry.g_22_up, geometry.g_22_down
            else:
                J_up, J_down = yup(geometry.J, transform), ydown(geometry.J, transform)
                g22_up, g22_down = yup(geometry.g_22, transform), ydown(geometry.g_22, transform)

            def div_par_product(f: jnp.ndarray) -> jnp.ndarray:
                f_up, f_down = yup(f, transform), ydown(f, transform)
                return div_par_single(f_up, f_down, J_up, J_down, g22_up, g22_down, geometry.dy, geometry.J)

            density_advection = div_par_product(N * V)
            pressure_advection = div_par_product(P * V)
            # No AA factor here at all (unlike the else branch's `AA *
            # Div_par_fvv(Nlim, V, ...)`, which multiplies N -- not NV --
            # by V) -- NV already carries it (NV = AA*N*V), matching
            # evolve_momentum.py's own isMMS branch note.
            momentum_advection = div_par_product(NV * V)
            ddt_N = -density_advection + density_perp + density_source + source
            ddt_P = (
                -(5.0 / 3.0) * pressure_advection
                + (2.0 / 3.0) * V * grad_par(P_up, P_down, geometry.dy, geometry.g_22)
                + (5.0 / 3.0) * pressure_perp
                + pressure_source + (2.0 / 3.0) * energy_source
            )
            ddt_NV = -momentum_advection - grad_par(P_up, P_down, geometry.dy, geometry.g_22) \
                + dagp(DnnNVn, logPlim) + momentum_source
        else:
            # task #184 (correcting task #180's own docstring claim): real
            # hermes-3's `yboundary` (bout/yboundary_regions.hxx::
            # YBoundary::init, the SAME class sheath_boundary_parallel.cxx
            # uses) defaults `inner_x=false`, and `neutral_mixed.cxx:32`'s
            # `yboundary.init(options)` (`options = alloptions[name]`, the
            # species section, e.g. `[h]`) is never overridden by any real
            # example -- confirmed from source, not assumed. So this wall
            # boundary only ever applies at OUTER x crossings, exactly like
            # sheath_boundary_parallel's own `double_outer` convention --
            # task #180's "applies at every is_boundary point" claim was an
            # unverified assumption in this module's own docstring, found
            # wrong while root-causing a ~1e9-scale `ddt(NVh)` mismatch at
            # the INNER boundary (x=2) against real hermes-3 (task #184).
            double_outer = transform.forward.is_boundary_outer & transform.backward.is_boundary_outer
            valid = ~double_outer
            N_next_fwd, P_next_fwd, V_next_fwd = neutral_wall_boundary_values(N, N_down, V, P, valid)
            N_next_bwd, P_next_bwd, V_next_bwd = neutral_wall_boundary_values(N, N_up, V, P, valid)

            # Pre-blend each override against its own natural (non-
            # overridden) value using is_boundary_outer, matching
            # evolve_density.py's own established pattern -- div_par_mod's
            # internal f_up_bndry/f_down_bndry gating uses the general
            # (shared, not neutral_mixed-specific) is_boundary, so the
            # override array itself must already equal the natural value
            # at inner-boundary points for that blend to be a no-op there.
            N_next_fwd = jnp.where(transform.forward.is_boundary_outer, N_next_fwd, N_up)
            N_next_bwd = jnp.where(transform.backward.is_boundary_outer, N_next_bwd, N_down)
            P_next_fwd = jnp.where(transform.forward.is_boundary_outer, P_next_fwd, P_up)
            P_next_bwd = jnp.where(transform.backward.is_boundary_outer, P_next_bwd, P_down)
            V_next_fwd = jnp.where(transform.forward.is_boundary_outer, V_next_fwd, V_up)
            V_next_bwd = jnp.where(transform.backward.is_boundary_outer, V_next_bwd, V_down)
            Nlim_next_fwd = jnp.maximum(N_next_fwd, density_floor)
            Nlim_next_bwd = jnp.maximum(N_next_bwd, density_floor)

            density_advection, _ = div_par_mod(
                N, V, sound_speed_n, transform, fv_geometry, dissipative=False, bndry_flux=True,
                f_up_bndry=N_next_fwd, f_down_bndry=N_next_bwd, v_up_bndry=V_next_fwd, v_down_bndry=V_next_bwd,
            )
            ddt_N = -density_advection + density_perp + density_source + source

            pressure_advection, _ = div_par_mod(
                P, V, sound_speed_n, transform, fv_geometry, dissipative=False, bndry_flux=True,
                f_up_bndry=P_next_fwd, f_down_bndry=P_next_bwd, v_up_bndry=V_next_fwd, v_down_bndry=V_next_bwd,
            )
            P_up_ov = jnp.where(transform.forward.is_boundary_outer, P_next_fwd, P_up)
            P_down_ov = jnp.where(transform.backward.is_boundary_outer, P_next_bwd, P_down)
            ddt_P = (
                -(5.0 / 3.0) * pressure_advection
                + (2.0 / 3.0) * V * grad_par(P_up_ov, P_down_ov, geometry.dy, geometry.g_22)
                + (5.0 / 3.0) * pressure_perp
                + pressure_source + (2.0 / 3.0) * energy_source
            )

            V_up_ov = jnp.where(transform.forward.is_boundary_outer, V_next_fwd, V_up)
            V_down_ov = jnp.where(transform.backward.is_boundary_outer, V_next_bwd, V_down)
            Nlim_up_ov = jnp.where(transform.forward.is_boundary_outer, Nlim_next_fwd, jnp.maximum(N_up, density_floor))
            Nlim_down_ov = jnp.where(transform.backward.is_boundary_outer, Nlim_next_bwd, jnp.maximum(N_down, density_floor))
            Bxy_up, Bxy_down = yup(geometry.Bxy, transform), ydown(geometry.Bxy, transform)
            momentum_advection = div_par_fvv(
                Nlim, Nlim_up_ov, Nlim_down_ov, V, V_up_ov, V_down_ov, sound_speed_n,
                geometry.Bxy, Bxy_up, Bxy_down, geometry.dy, geometry.g_22,
            )
            ddt_NV = -AA * momentum_advection - grad_par(P_up_ov, P_down_ov, geometry.dy, geometry.g_22) \
                + dagp(DnnNVn, logPlim) + momentum_source

        if neutral_viscosity:
            viscosity_par, _ = div_par_k_grad_par_mod(
                eta_n, V, geometry.dy, transform, fv_geometry, bndry_flux=False,
            )
            viscosity_perp = dagp(eta_n, V)
            viscosity_source = viscosity_par + viscosity_perp
            ddt_NV = ddt_NV + viscosity_source
            # Real C++'s own comment: "not (yet) balanced by a viscous
            # heating term" -- a bookkeeping correction, not true
            # dissipative heating, replicated as a quirk of the real binary.
            ddt_P = ddt_P - (2.0 / 3.0) * V * viscosity_source
    else:
        # Real C++: `if (evolve_momentum) {...} else { ddt(Nn)=0.0/
        # ddt(Pn)=0.0/ddt(NVn)=0; Snv=0; }` -- perpendicular diffusion and
        # sources still apply (computed above/below unconditionally), only
        # the parallel-advection-driven parts vanish. neutral_viscosity is
        # nested inside the real C++'s own `if (evolve_momentum)` block, so
        # it's irrelevant here regardless of its own flag value.
        ddt_N = density_perp + density_source + source
        ddt_P = (5.0 / 3.0) * pressure_perp + pressure_source + (2.0 / 3.0) * energy_source
        ddt_NV = jnp.zeros_like(N)

    if neutral_conduction:
        conduction_par, _ = div_par_k_grad_par_mod(
            kappa_n, T, geometry.dy, transform, fv_geometry, bndry_flux=False,
        )
        conduction_perp = dagp(kappa_n, T)
        ddt_P = ddt_P + (2.0 / 3.0) * (conduction_par + conduction_perp)

    return ddt_N, ddt_NV, ddt_P
