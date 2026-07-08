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

from bsting_rf.fci.transform import FCITransform, ydown, yup
from bsting_rf.grid.geometry import Geometry
from bsting_rf.operators.finite_volume import FVGeometry, div_par_k_grad_par_mod, div_par_mod
from bsting_rf.operators.parallel import div_par_single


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
) -> jnp.ndarray:
    """ddt(P) for a single species, no ExB/electromagnetic terms."""
    Nlim = jnp.maximum(N, density_floor)
    Pfloor = jnp.maximum(P, 0.0)
    T = Pfloor / Nlim

    if wave_speed is None:
        wave_speed = jnp.sqrt(T / AA)

    V_up, V_down = yup(V, transform), ydown(V, transform)

    advection, _ = div_par_mod(P, V, wave_speed, transform, fv_geometry, dissipative=dissipative)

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
    work_done = div_par_single(V_up, V_down, J_up, J_down, g22_up, g22_down, geometry.dy, geometry.J)

    ddt_P = -advection - (2.0 / 3.0) * Pfloor * work_done

    if kappa_par is not None:
        conduction, _ = div_par_k_grad_par_mod(
            kappa_par, T, geometry.dy, transform, fv_geometry, bndry_flux=False,
            k_up=kappa_par_up, k_down=kappa_par_down,
        )
        ddt_P += (2.0 / 3.0) * conduction

    ddt_P += source + (2.0 / 3.0) * energy_source
    ddt_P += Nlim * T - P  # zero here since T := Pfloor/Nlim, kept for exactness

    return ddt_P
