"""Neutral species (density+momentum+pressure combined), ported from
hermes-3's neutral_mixed.cxx. Unlike ions/electrons (evolve_density +
evolve_momentum + evolve_pressure, composed from outside by rhs.py),
hermes-3 implements a neutral species as one self-contained component, and
this module mirrors that directly rather than trying to force-fit it onto
the ion/electron functions.

Group-2 minimal scope, matching every default-*off* option in the C++:
no flux_limit/diffusion_limit, no freeze_low_density, no low-density/
low-temperature source terms, no preconditioning.
``use_finite_difference=False`` (the default) -- so perpendicular
diffusion uses the same ``div_a_grad_perp_fv``/``dagp_fv`` operator
``anomalous_diffusion_3d`` already uses, but driven by ``log(Pnlim)`` (a
combined density+temperature-gradient closure: ``V_perp =
-Dnn*(Grad_perp(Nn)/Nn + Grad_perp(Tn)/Tn) = -Dnn*Grad_perp(log(Pnlim))``)
rather than raw N/T independently -- a genuinely different closure from
anomalous_diffusion_3d's, not a simplification of it.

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
py`` was:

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

from bsting_rf.fci.transform import FCITransform, ydown, yup
from bsting_rf.grid.geometry import Geometry
from bsting_rf.operators.finite_volume import FVGeometry, div_par_k_grad_par_mod, div_par_mod
from bsting_rf.operators.parallel import div_par_fvv, grad_par
from bsting_rf.operators.perpendicular import div_a_grad_perp_fv
from bsting_rf.physics.sheath_boundary_parallel import dirichlet_o2, extrapolate_sheath_o2


def neutral_wall_boundary_values(
    N_this: jnp.ndarray, N_prev: jnp.ndarray, V_this: jnp.ndarray, P_this: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """The guard ("_next") values neutral_mixed.cxx's wall boundary writes
    for N/P/V (and NV, identical formula to V) -- see module docstring."""
    N_next = dirichlet_o2(N_this, extrapolate_sheath_o2(N_this, N_prev))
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
    dagp_fv_factors: dict[str, jnp.ndarray],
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
    0.1 m / rho_s0).
    """
    Nlim = jnp.maximum(N, density_floor)
    V = NV / (AA * Nlim)
    T = P / Nlim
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

    N_up, N_down = yup(N, transform), ydown(N, transform)
    V_up, V_down = yup(V, transform), ydown(V, transform)
    P_up, P_down = yup(P, transform), ydown(P, transform)

    N_next_fwd, P_next_fwd, V_next_fwd = neutral_wall_boundary_values(N, N_down, V, P)
    N_next_bwd, P_next_bwd, V_next_bwd = neutral_wall_boundary_values(N, N_up, V, P)
    Nlim_next_fwd = jnp.maximum(N_next_fwd, density_floor)
    Nlim_next_bwd = jnp.maximum(N_next_bwd, density_floor)

    density_advection, _ = div_par_mod(
        N, V, sound_speed_n, transform, fv_geometry, dissipative=False, bndry_flux=True,
        f_up_bndry=N_next_fwd, f_down_bndry=N_next_bwd, v_up_bndry=V_next_fwd, v_down_bndry=V_next_bwd,
    )
    density_perp = div_a_grad_perp_fv(
        DnnNn, logPlim, dagp_fv_factors["XX"], dagp_fv_factors["XZ"],
        dagp_fv_factors["ZX"], dagp_fv_factors["ZZ"], dagp_fv_factors["volume"], upwind=False,
    )
    ddt_N = -density_advection + density_perp + density_source + source

    pressure_advection, _ = div_par_mod(
        P, V, sound_speed_n, transform, fv_geometry, dissipative=False, bndry_flux=True,
        f_up_bndry=P_next_fwd, f_down_bndry=P_next_bwd, v_up_bndry=V_next_fwd, v_down_bndry=V_next_bwd,
    )
    P_up_ov = jnp.where(transform.forward.is_boundary, P_next_fwd, P_up)
    P_down_ov = jnp.where(transform.backward.is_boundary, P_next_bwd, P_down)
    pressure_perp = div_a_grad_perp_fv(
        DnnPn, logPlim, dagp_fv_factors["XX"], dagp_fv_factors["XZ"],
        dagp_fv_factors["ZX"], dagp_fv_factors["ZZ"], dagp_fv_factors["volume"], upwind=False,
    )
    ddt_P = (
        -(5.0 / 3.0) * pressure_advection
        + (2.0 / 3.0) * V * grad_par(P_up_ov, P_down_ov, geometry.dy, geometry.g_22)
        + (5.0 / 3.0) * pressure_perp
        + pressure_source + (2.0 / 3.0) * energy_source
    )

    if neutral_conduction:
        conduction_par, _ = div_par_k_grad_par_mod(
            kappa_n, T, geometry.dy, transform, fv_geometry, bndry_flux=False,
        )
        conduction_perp = div_a_grad_perp_fv(
            kappa_n, T, dagp_fv_factors["XX"], dagp_fv_factors["XZ"],
            dagp_fv_factors["ZX"], dagp_fv_factors["ZZ"], dagp_fv_factors["volume"], upwind=False,
        )
        ddt_P = ddt_P + (2.0 / 3.0) * (conduction_par + conduction_perp)

    V_up_ov = jnp.where(transform.forward.is_boundary, V_next_fwd, V_up)
    V_down_ov = jnp.where(transform.backward.is_boundary, V_next_bwd, V_down)
    Nlim_up_ov = jnp.where(transform.forward.is_boundary, Nlim_next_fwd, jnp.maximum(N_up, density_floor))
    Nlim_down_ov = jnp.where(transform.backward.is_boundary, Nlim_next_bwd, jnp.maximum(N_down, density_floor))
    Bxy_up, Bxy_down = yup(geometry.Bxy, transform), ydown(geometry.Bxy, transform)
    momentum_advection = div_par_fvv(
        Nlim, Nlim_up_ov, Nlim_down_ov, V, V_up_ov, V_down_ov, sound_speed_n,
        geometry.Bxy, Bxy_up, Bxy_down, geometry.dy, geometry.g_22,
    )
    momentum_perp = div_a_grad_perp_fv(
        DnnNVn, logPlim, dagp_fv_factors["XX"], dagp_fv_factors["XZ"],
        dagp_fv_factors["ZX"], dagp_fv_factors["ZZ"], dagp_fv_factors["volume"], upwind=False,
    )
    ddt_NV = -AA * momentum_advection - grad_par(P_up_ov, P_down_ov, geometry.dy, geometry.g_22) \
        + momentum_perp + momentum_source

    if neutral_viscosity:
        viscosity_par, _ = div_par_k_grad_par_mod(
            eta_n, V, geometry.dy, transform, fv_geometry, bndry_flux=False,
        )
        viscosity_perp = div_a_grad_perp_fv(
            eta_n, V, dagp_fv_factors["XX"], dagp_fv_factors["XZ"],
            dagp_fv_factors["ZX"], dagp_fv_factors["ZZ"], dagp_fv_factors["volume"], upwind=False,
        )
        viscosity_source = viscosity_par + viscosity_perp
        ddt_NV = ddt_NV + viscosity_source
        # Real C++'s own comment: "not (yet) balanced by a viscous heating
        # term" -- this is a bookkeeping correction, not true dissipative
        # heating, replicated as a quirk of the real binary.
        ddt_P = ddt_P - (2.0 / 3.0) * V * viscosity_source

    return ddt_N, ddt_NV, ddt_P
