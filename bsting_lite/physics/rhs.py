"""The RHS: a fixed, direct composition of physics terms into dstate/dt.

Deliberately NOT a hermes-3/BOUT++-style dynamic component pipeline (see the
plan's RHS design note) -- but the *sequence and semantics* are still
transcribed directly from ``component_scheduler.cxx``, not invented:

    ComponentScheduler::transform(state):
        for c in components: c.transform(state)   # pass 1
        for c in components: c.finally(state)      # pass 2

Since bsting_lite's species/component set is static (fixed by ``RunConfig`` at
``build_rhs`` time, not parsed from a runtime string), this two-pass
structure becomes a fixed, unrolled Python sequence of calls to the already-
validated physics functions -- no registry, no dynamic dispatch, just plain
function calls building up a scratch ("working") dict per species. This
mirrors hermes-3's own shared, mutable ``Options state`` tree threaded
through every component call, except the "tree" here is a plain Python dict
built once per ``rhs()`` call and never touches the actual integrated
``State`` pytree until the very end.

Before either pass: x-direction (radial/plasma-edge) boundary conditions
are applied to each species' density/momentum/pressure per its
``SpeciesConfig.{density,momentum,pressure}_bc`` (``_apply_x_boundary_
conditions``, see ``physics/boundary_x.py``) -- matching where BOUT++'s own
Solver sets these on its state fields, before the physics model's rhs()
ever runs. A ``None`` ``*_bc`` leaves that field's x guard cells untouched
(this project's behaviour before x boundary conditions existed at all).

Pass 1 ("transform"), in this fixed order (matching what
``[hermes] components = h+, e, collisions, sheath_boundary_parallel,
electron_force_balance`` expands to -- see component_scheduler.cxx):

    1. Each species' own evolve_density/evolve_momentum/evolve_pressure:
       read N/NV/P from the integrated State, derive V = NV/(AA*Nlim) and
       T = P/Nlim. (``_build_working_species``)
    2. Closures (quasineutral/zero_current): derive N or V for species that
       don't evolve them directly, from other species' already-resolved
       N/V. (``_resolve_closures``)
    3. anomalous_diffusion_3d (default) / anomalous_diffusion (2D
       z-averaged, opt-in per species via
       ``SpeciesConfig.anomalous_diffusion_z_averaged``): adds
       density/momentum/energy_source contributions per species.
       (``_apply_anomalous_diffusion``)
    4. diamagnetic_drift (gated by ``config.drift.enable_diamagnetic_drift``):
       an Arakawa-bracket density/momentum/energy_source correction per
       charged species, purely algebraic (no cross-species coupling, no
       yup/ydown) -- see physics/drifts.py. (``_apply_diamagnetic_drift``)
    4b. vorticity/ExB (gated by ``config.include_vorticity`` or
        ``config.drift.enable_exb_drift``): if ``include_vorticity``, Phi is
        solved self-consistently from ``state["fields"]["vorticity"]``
        (``physics/vorticity.py::solve_phi``) and vorticity's own
        diamagnetic energy_source correction is applied
        (``_apply_vorticity_diamagnetic``); otherwise, if
        ``drift.enable_exb_drift``, Phi is a *prescribed* external input
        (``state["fields"]["phi"]``). Either way the resulting Phi feeds an
        Arakawa-bracket advection term (N/NV/P) plus evolve_momentum's
        parallel electric-field force. (``_apply_exb_drift``)

        ``_apply_sheath_boundary`` runs here too, before
        ``_apply_exb_drift``: real hermes-3 writes sheath_boundary_
        parallel's boundary-corrected phi guard values back into
        ``state["fields"]["phi"]``, and ``EvolveMomentum::finally()`` (home
        of the ExB parallel-force term, ``-Z*N*Grad_par(phi)``) always
        runs in the scheduler's second pass, so it always sees the
        corrected value. ``_apply_exb_drift`` needs that same correction
        (``physics/sheath_boundary_parallel.py::free_boundary_phi_guard``)
        threaded into its own ``Grad_par(phi)`` or it uses phi's raw,
        invalid (field-line-left-domain) FCI same-direction interpolation
        at boundary points instead. Step 6 below still runs
        ``_apply_sheath_boundary`` as a fallback for configurations with
        neither ``include_vorticity`` nor ``drift.enable_exb_drift`` (no
        phi to correct there).
    5. collisions: iterates every electron-ion and ion-ion pair, adding
       momentum/energy_source contributions to both species in each pair.
       (``_apply_collisions``)
    5b. thermal_force (gated by ``config.include_thermal_force``):
        electron-ion (0.71 Z^2 n Grad_par(Te)) and ion-ion (light/heavy
        pairs only) parallel thermal force momentum_source contributions.
        Does not touch or read collision_frequency, so its position
        relative to 5d below doesn't matter. (``_apply_thermal_force``)
    5d. ionisation / recombination / charge_exchange (gated by
        ``config.include_{ionisation,recombination,charge_exchange}``):
        AMJUEL/Amjuel atomic reaction rates for every (neutral, ion)
        SpeciesConfig pair with matching AA (this project's "same isotope"
        proxy). ``_apply_charge_exchange`` also *adds* to both species'
        collision_frequency (matching hydrogen_charge_exchange.cxx's own
        ``add(atom1["collision_frequency"], atom_rate); add(ion1[...],
        ion_rate);``) -- must run before 5c/5c-2 below, which *read*
        collision_frequency. (``_apply_ionisation``, ``_apply_recombination``,
        ``_apply_charge_exchange``)
    5c. electron_viscosity / ion_viscosity (gated by
        ``config.include_{electron,ion}_viscosity``, parallel-only scope):
        Braginskii parallel viscosity momentum_source (and, for ions,
        energy_source heating) contributions -- both need the *complete*
        collision_frequency (collisions + charge_exchange), so must run
        after both. Real hermes-3's own validated component order confirms
        this: ``reactions`` is listed before ``thermal_force,
        electron_viscosity, ion_viscosity`` in every combined-physics
        BOUT.inp this project has built. (``_apply_electron_viscosity``,
        ``_apply_ion_viscosity``)
    5c-2. thermal_conduction (gated per-species by
        ``SpeciesConfig.thermal_conduction``, matching
        ``anomalous_diffusion_3d``'s per-species-not-RunConfig-level
        gating): parallel heat conduction, ``kappa_par = kappa_coefficient *
        Pfloor * tau / AA`` from ``collision_frequency`` -- same complete-
        collision_frequency requirement as 5c, must run after 5d (real
        hermes-3 doesn't have this ordering constraint, since
        EvolvePressure's kappa_par is built in the scheduler's second pass,
        which always runs after every component's first pass regardless
        of listed order; bsting_lite's rhs() is a single fixed-order pass,
        so it must get this ordering right explicitly). Stored into
        ``working[name]["kappa_par"]`` for ``_finally_pass`` to hand to
        ``evolve_pressure``. (``_apply_thermal_conduction``)
    6. sheath_boundary_parallel: computes the boundary-guard overrides
       (Ni_next/Pi_next/Vi_next) evolve_momentum needs at points where a
       field line leaves the domain. Actually invoked at step 4b above when
       ``include_vorticity`` or ``drift.enable_exb_drift`` is set (see
       that step's own note); this step is the fallback call for every
       other configuration. (``_apply_sheath_boundary``)
    6b. recycling (gated by ``config.include_target_recycling``,
        target/y-boundary branch only -- see physics/recycling.py):
        converts each recycling-enabled ion's outward sheath particle flux
        (using sheath_boundary_parallel's Ni_next/Vi_next above, so must
        run after it) into a density/energy_source contribution on its
        matching (AA) neutral species. (``_apply_target_recycling``)
    7. electron_force_balance: computes Epar from the electron pressure
       gradient and applies the resulting force to every other charged
       species' momentum_source. (``_apply_electron_force_balance``)
    8. sound_speed: the shared fastest_wave every evolve_*'s Div_par_fvv/
       Div_par_mod dissipation term reads, when ``config.include_sound_speed``.
       Otherwise each species falls back to its own ``sqrt(T/AA)``, exactly
       replicating evolve_{density,momentum,pressure}.cxx's own per-species
       fallback -- see ``_finally_pass``. (``_compute_fastest_wave``)

Pass 2 ("finally"), also in species order: evolve_density/momentum/pressure
compute the actual ddt(N)/ddt(NV)/ddt(P) using everything accumulated in
pass 1. (``_finally_pass``)
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import jax.tree_util as jtu

from bsting_lite.config.schema import RunConfig
from bsting_lite.fci.transform import FCITransform, ydown, yup
from bsting_lite.grid.geometry import Geometry
from bsting_lite.operators.finite_volume import FVGeometry
from bsting_lite.physics.electron_force_balance import (
    electron_force_balance_epar,
    electron_force_balance_ion_force,
)
from bsting_lite.physics.evolve_density import evolve_density
from bsting_lite.physics.evolve_momentum import evolve_momentum
from bsting_lite.physics.evolve_pressure import evolve_pressure
from bsting_lite.physics.neutral_mixed import neutral_mixed as _neutral_mixed
from bsting_lite.physics.anomalous_diffusion_3d import anomalous_diffusion_3d
from bsting_lite.physics.anomalous_diffusion import anomalous_diffusion as _anomalous_diffusion_z_averaged
from bsting_lite.physics.collisions import (
    collide,
    electron_electron_collision_frequency,
    electron_ion_collision_frequency,
    electron_ion_momentum_coefficient,
    electron_neutral_collision_frequency,
    ion_ion_collision_frequency,
    ion_neutral_collision_frequency,
    neutral_neutral_collision_frequency,
)
from bsting_lite.operators.parallel import grad_par
from bsting_lite.operators.tridiag import thomas_solve_along_y
from bsting_lite.physics.boundary_x import XBoundaryCondition, apply_x_boundary, apply_x_boundary_to_ddt
from bsting_lite.physics.drifts import diamagnetic_drift_sources, exb_advection_term, exb_parallel_force
from bsting_lite.physics.quasineutral import quasineutral_density
from bsting_lite.physics.fixed_fraction_ions import fixed_fraction_density
from bsting_lite.physics.fixed_fraction_radiation import fixed_fraction_radiated_power
from bsting_lite.physics.recycling import target_recycling_source
from bsting_lite.physics.sheath_boundary_parallel import (
    apply_phi_wall_floor,
    dirichlet_o2,
    electron_sheath_heat_flux,
    electron_velocity,
    free_boundary_phi_guard,
    free_boundary_phisheath,
    interpolate_sheath_o1,
    ion_boundary_values,
    ion_sum_term,
    limit_free,
    zero_current_phi,
)
from bsting_lite.physics.sound_speed import sound_speed as _sound_speed
from bsting_lite.physics.state import State
from bsting_lite.physics.thermal_force import electron_ion_thermal_force, ion_ion_thermal_force
from bsting_lite.physics.electron_viscosity import electron_viscosity as _electron_viscosity
from bsting_lite.physics.ion_viscosity import ion_viscosity as _ion_viscosity
from bsting_lite.physics.amjuel_hyd_ionisation import amjuel_hyd_ionisation
from bsting_lite.physics.amjuel_hyd_recombination import amjuel_hyd_recombination
from bsting_lite.physics.hydrogen_charge_exchange import (
    hydrogen_charge_exchange_same_isotope,
    hydrogen_charge_exchange_same_isotope_energy,
    hydrogen_charge_exchange_cross_isotope,
)
from bsting_lite.physics.relax_potential import relax_potential_ddt_phi1
from bsting_lite.physics.sheath_closure import (
    mixture_sound_speed,
    sheath_closure_divj,
    sheath_closure_heat_flux,
    sheath_closure_sink_flux,
)
from bsting_lite.physics.vorticity import (
    diamagnetic_energy_source,
    diamagnetic_vort_source,
    exb_advection_vort,
    parallel_current_vort_source,
    pi_hat,
    relax_phi_boundary_ddt,
    sheath_phi_boundary_value,
    solve_phi,
)
from bsting_lite.physics.zero_current import zero_current_velocity
from bsting_lite.operators.laplacian import (
    build_laplacian_coeffs,
    compute_laplacian_eigenvalue_bounds_lanczos,
    factorize_laplacian_per_plane,
    factorize_laplacian_variational_banded,
)

# Warm-start relaxation rate for the Chebyshev x0 auxiliary field -- a
# point inside the confirmed-safe plateau (epsilon=1 to 1e4 all within
# ~1% of each other), away from the ~0.3 edge where stiffness sets in.
# Not user-tunable: only this value has been validated.
_CHEBYSHEV_WARM_START_EPSILON = 100.0

RHS = Callable[[float, State, Any], State]


class RhsArgs(NamedTuple):
    """Optional `args` payload for `rhs(t, state, args)` -- carries the
    same geometry/transform/fv_geometry/dagp_fv_factors `build_rhs`
    already closes over, but as genuine traced pytree leaves instead of
    Python-closure captures.

    Why this exists: `integrate/backward_euler.py::_integrate_segment`
    must mark `rhs` itself `static_argnames` in its `jax.jit` (a Python
    callable can't be a traced pytree leaf), so when it traces through
    `rhs`'s body, every array `rhs` reaches via `build_rhs`'s closure --
    not just `state`/`args` -- gets embedded as a literal XLA constant
    baked into the compiled executable. At small grids this is harmless;
    at production resolution the embedded constants grow large enough to
    trigger GPU memory corruption (`CUDA_ERROR_ILLEGAL_ADDRESS`) inside
    the compiled executable.

    `rhs`'s body below checks `isinstance(args, RhsArgs)` and, only when
    true, shadows its four closed-over names with these fields for the
    rest of that call -- so every other `build_rhs(...)` call site (which
    passes `args=None` or something unrelated) keeps hitting the original
    closure-based path, unchanged. Only `cli/run.py`'s production path
    opts in by constructing one of these and passing it as
    `integrate(..., args=...)`.
    """

    geometry: Geometry
    transform: FCITransform
    fv_geometry: FVGeometry
    dagp_fv_factors: dict[str, jnp.ndarray] | None

WorkingSpecies = dict[str, Any]
Working = dict[str, WorkingSpecies]

_NEUMANN_0 = XBoundaryCondition("neumann", 0.0)


def _build_working_species(state: State, config: RunConfig) -> Working:
    """Pass 1, step 1: each species' own N/NV/V/P/T. ``State`` always
    carries real (if unevolved, just pinned/placeholder) density/momentum/
    pressure arrays for every species -- see physics/state.py -- so these
    are always read directly and are never ``None``; only the ``evolve_*``
    flags (checked later, in ``_finally_pass``) decide whether a species
    actually gets a nonzero ddt for them. Closures (quasineutral/
    zero_current, next) may still override N/V below.

    ``density_source``/``pressure_source`` are seeded from
    ``SpeciesConfig.density_source``/``pressure_source`` (the real
    hermes-3 ``[N{name}]``/``[P{name}] source=`` prescribed particle/
    pressure source, already normalized by the loader) rather than a bare
    ``0.0`` -- every other physics term below still ``+``\\ s its own
    contribution on top, exactly matching real hermes-3's own
    ``add(species["density_source"], final_source)`` in
    ``evolve_density.cxx``/``evolve_pressure.cxx``, which is one of the
    first writes to this field, not the only one.

    ``Nlim`` for computing V/T uses ``jnp.maximum(jnp.abs(N), density_floor)``,
    not ``jnp.maximum(N, density_floor)``: flooring a negative guard-cell
    overshoot (e.g. N=-0.8, from a steep Dirichlet BC's linear
    extrapolation) straight to ``density_floor`` (e.g. 1e-5) inflates
    V=NV/Nlim and T=P/Nlim by orders of magnitude at that one cell, which
    then poisons the adjacent interior cells' own fluxes -- a genuine,
    dt-independent instability. Using ``jnp.abs(N)`` keeps the divisor at
    the same physical magnitude the overshoot itself implies, without
    changing the ordinary case (N >= 0, where ``abs(N) == N``)."""
    working: Working = {}
    for sp in config.species_config:
        sp_state = state["species"][sp.name]
        N, NV, P = sp_state["density"], sp_state["momentum"], sp_state["pressure"]
        Nlim = jnp.maximum(jnp.abs(N), sp.density_floor)
        # sp.density_source/momentum_source/pressure_source are baked at
        # config-load time from BOUT.inp `source=` expressions, evaluated
        # against coordinates that are unconditionally float64 and live
        # outside state/geometry -- cast to N's dtype here so a species
        # with a spatial `source=` doesn't silently promote its whole
        # density_source-derived ddt chain back to float64 under
        # float32_state.
        working[sp.name] = {
            "N": N,
            "NV": NV,
            "P": P,
            "V": NV / (sp.AA * Nlim),
            "T": jnp.maximum(P, 0.0) / Nlim,
            "density_source": jnp.asarray(sp.density_source, dtype=N.dtype) if sp.density_source is not None else 0.0,
            "momentum_source": jnp.asarray(sp.momentum_source, dtype=N.dtype) if sp.momentum_source is not None else 0.0,
            "energy_source": 0.0,
            "pressure_source": jnp.asarray(sp.pressure_source, dtype=N.dtype) if sp.pressure_source is not None else 0.0,
            "collision_frequency": 0.0,
        }
    return working


def _resolve_closures(working: Working, config: RunConfig) -> None:
    """Pass 1, step 2: quasineutral/zero_current closures, from other
    species' N/V (from step 1, or a config error if those in turn also
    need a closure resolved from *this* species -- not supported, and not
    needed by any configuration validated so far: e.g. electrons under
    quasineutral+zero_current are resolved from ion species that evolve
    their own density/momentum directly)."""
    electron = next((s for s in config.species_config if s.is_electron), None)
    for sp in config.species_config:
        w = working[sp.name]
        if sp.fixed_fraction is not None:
            # fixed_fraction_ions.cxx: this species' density = fraction *
            # electron density -- see physics/fixed_fraction_ions.py.
            w["N"] = fixed_fraction_density(working[electron.name]["N"], sp.fixed_fraction)
            w["T"] = jnp.maximum(w["P"], 0.0) / jnp.maximum(w["N"], sp.density_floor)

        if sp.quasineutral:
            charge_density_other = sum(
                (other.charge * working[other.name]["N"])
                for other in config.species_config
                if other.name != sp.name and other.charge != 0.0
            )
            w["N"] = quasineutral_density(charge_density_other, sp.charge)
            w["T"] = jnp.maximum(w["P"], 0.0) / jnp.maximum(w["N"], sp.density_floor)

        if sp.zero_current:
            current_other = sum(
                (other.charge * working[other.name]["N"] * working[other.name]["V"])
                for other in config.species_config
                if other.name != sp.name and other.charge != 0.0
            )
            w["V"] = zero_current_velocity(current_other, w["N"], sp.charge)


def _apply_anomalous_diffusion(
    working: Working, config: RunConfig, dagp_fv_factors: dict[str, jnp.ndarray] | None,
    mxg: int, geometry: Geometry,
) -> None:
    for sp in config.species_config:
        if sp.anomalous_D is None and sp.anomalous_chi is None and sp.anomalous_nu is None:
            continue
        w = working[sp.name]
        # Same float64-leak class as _build_working_species' source casts
        # above -- a spatially-varying anomalous_D/chi/nu= stays float64
        # outside state/geometry and would otherwise contaminate
        # density_source, momentum_source, and energy_source together
        # under float32_state.
        D = jnp.asarray(sp.anomalous_D, dtype=w["N"].dtype) if sp.anomalous_D is not None else None
        chi = jnp.asarray(sp.anomalous_chi, dtype=w["N"].dtype) if sp.anomalous_chi is not None else None
        nu = jnp.asarray(sp.anomalous_nu, dtype=w["N"].dtype) if sp.anomalous_nu is not None else None
        if sp.anomalous_diffusion_z_averaged:
            ds, ms, es = _anomalous_diffusion_z_averaged(
                w["N"], sp.AA, geometry, T=w["T"], V=w["V"],
                D=D, chi=chi, nu=nu,
            )
        elif sp.use_finite_difference:
            ds, ms, es = anomalous_diffusion_3d(
                w["N"], sp.AA, None, mxg, T=w["T"], V=w["V"],
                D=D, chi=chi, nu=nu,
                use_finite_difference=True, geometry=geometry,
            )
        else:
            if dagp_fv_factors is None:
                raise ValueError(
                    f"species '{sp.name}' has anomalous diffusion coefficients set but no "
                    "dagp_fv_factors were given to build_rhs()"
                )
            ds, ms, es = anomalous_diffusion_3d(
                w["N"], sp.AA, dagp_fv_factors, mxg, T=w["T"], V=w["V"],
                D=D, chi=chi, nu=nu,
            )
        w["density_source"] = w["density_source"] + ds
        w["momentum_source"] = w["momentum_source"] + ms
        w["energy_source"] = w["energy_source"] + es


def _apply_diamagnetic_drift(working: Working, config: RunConfig, geometry: Geometry) -> None:
    """Skips species with zero charge (neutrals) -- matches
    ``DiamagneticDriftFCI::transform``'s own ``|charge| < 1e-5`` guard.
    Purely algebraic per species (no cross-species coupling, no yup/ydown),
    unlike every other cross-term in this module.
    """
    for sp in config.species_config:
        if sp.charge == 0.0:
            continue
        w = working[sp.name]
        ds, ms, es = diamagnetic_drift_sources(w["N"], w["T"], w["P"], w["NV"], sp.charge, geometry)
        w["density_source"] = w["density_source"] + ds
        w["momentum_source"] = w["momentum_source"] + ms
        w["energy_source"] = w["energy_source"] + es


def _apply_exb_drift(
    working: Working,
    config: RunConfig,
    geometry: Geometry,
    transform: FCITransform,
    phi: jnp.ndarray,
    phi_up: jnp.ndarray | None = None,
    phi_down: jnp.ndarray | None = None,
) -> None:
    """``phi`` is a prescribed (not self-consistently solved) electrostatic
    potential -- see physics/drifts.py's module docstring. Skips species
    with zero charge, matching every evolve_*'s own ``fabs(charge) > 1e-5``/
    ``Z != 0.0`` guard.

    ``phi_up``/``phi_down`` (optional): the sheath-boundary-
    corrected Y-parallel-slice values for ``exb_parallel_force``'s own
    ``Grad_par(phi)`` -- see that function's own docstring and ``rhs.py``'s
    module docstring for why this is needed and how it's computed
    (``_apply_sheath_boundary`` must run, and its phi correction be
    threaded in here, BEFORE this call -- not after, as an earlier version
    of this pipeline had it).
    """
    for sp in config.species_config:
        if sp.charge == 0.0:
            continue
        w = working[sp.name]
        w["density_source"] = w["density_source"] + exb_advection_term(w["N"], phi, geometry)
        w["momentum_source"] = (
            w["momentum_source"]
            + exb_advection_term(w["NV"], phi, geometry)
            + exb_parallel_force(sp.charge, w["N"], phi, transform, geometry, phi_up, phi_down)
        )
        w["pressure_source"] = w["pressure_source"] + exb_advection_term(w["P"], phi, geometry)


def _apply_vorticity_diamagnetic(
    working: Working, config: RunConfig, geometry: Geometry, phi: jnp.ndarray,
) -> jnp.ndarray:
    """Vorticity's own diamagnetic term (distinct from
    ``_apply_diamagnetic_drift`` -- see physics/vorticity.py's module
    docstring): adds each charged species' energy_source correction, and
    returns the sum of ``DivJdia_species`` (needed for ddt(Vort)).

    Confirmed via ``component_scheduler.cxx`` (every component's
    ``transform()`` runs, for all components, before any component's
    ``finally()`` runs) plus a direct C++ call-counter probe on both the
    write (``vorticity.cxx``, inside ``Vorticity::transform()``) and read
    (``evolve_pressure.cxx``'s ``EvolvePressure::finally()``) sides that
    this contribution genuinely *is* visible to species pressure within
    the same ``rhs()`` call, for every component order used in this
    project -- an earlier version of this docstring wrongly blamed
    ComponentScheduler ordering for a discrepancy that was actually a
    missing ``bracket_factor`` in ``diamagnetic_energy_source`` itself
    (see that function's own docstring for the real bug and its fix).
    """
    total_divjdia = 0.0
    for sp in config.species_config:
        if sp.charge == 0.0:
            continue
        w = working[sp.name]
        divjdia = diamagnetic_vort_source(w["P"], geometry)
        w["energy_source"] = w["energy_source"] + diamagnetic_energy_source(
            w["P"], divjdia, phi, geometry, diamagnetic_polarisation=True,
        )
        total_divjdia = total_divjdia + divjdia
    return total_divjdia


def _compute_ddt_vorticity(
    working: Working,
    config: RunConfig,
    geometry: Geometry,
    transform: FCITransform,
    phi: jnp.ndarray,
    Vort: jnp.ndarray,
    divjdia_total: jnp.ndarray,
    divjextra_total: jnp.ndarray | float = 0.0,
) -> jnp.ndarray:
    ddt_vort = divjdia_total + exb_advection_vort(Vort, phi, geometry) + divjextra_total
    charges_N_V = [
        (sp.charge, working[sp.name]["N"], working[sp.name]["V"])
        for sp in config.species_config
        if sp.charge != 0.0
    ]
    ddt_vort = ddt_vort + parallel_current_vort_source(charges_N_V, geometry, transform)
    return ddt_vort


def _apply_sheath_closure(working: Working, config: RunConfig, phi: jnp.ndarray) -> jnp.ndarray:
    """sheath_closure.cxx port (see physics/sheath_closure.py). Adds
    ``DivJsh`` to the electron ``density_source`` and its own sheath heat
    flux to the electron ``energy_source`` (always, matching the real
    C++'s unconditional ``electrons.isSet("temperature")`` branch -- every
    bsting_lite species always has a ``T`` in ``working``, see
    ``_build_working_species``), then returns ``DivJsh`` so the caller can
    fold it into vorticity's optional ``fields["DivJextra"]`` term (see
    ``_compute_ddt_vorticity``). The ``sinks=true`` branch additionally
    subtracts a mixture-sound-speed density sink from every species and an
    energy sink from every non-electron species."""
    electron = next(sp for sp in config.species_config if sp.is_electron)
    we = working[electron.name]
    L_par = config.sheath_closure_connection_length
    divjsh = sheath_closure_divj(we["N"], phi, config.sheath_closure_potential_offset, L_par)
    we["density_source"] = we["density_source"] + divjsh
    we["energy_source"] = we["energy_source"] - sheath_closure_heat_flux(
        we["N"], we["T"], config.sheath_closure_gamma, L_par,
    )
    if config.sheath_closure_sinks:
        c_s = mixture_sound_speed(
            [(working[sp.name]["N"], working[sp.name]["T"], sp.AA) for sp in config.species_config]
        )
        for sp in config.species_config:
            w = working[sp.name]
            sheath_flux = sheath_closure_sink_flux(w["N"], c_s, L_par)
            w["density_source"] = w["density_source"] - sheath_flux
            if not sp.is_electron:
                w["energy_source"] = w["energy_source"] - jnp.maximum(
                    config.sheath_closure_gamma_ions * w["T"] * sheath_flux, 0.0
                )
    return divjsh


def _apply_collisions(working: Working, config: RunConfig) -> None:
    """Electron-electron/ion-ion/neutral-neutral self-collisions plus every
    electron-ion, ion-ion, electron-neutral, ion-neutral, and neutral-
    neutral cross pair. Self-collisions only ever contribute a
    collision_frequency, never a momentum/energy exchange
    (collisions.cxx's own ``if (&species1 != &species2)`` guard) -- but
    that collision_frequency itself IS a real, consumed quantity
    (``physics/{ion,electron}_viscosity.py``'s ``tau = 1/collision_
    frequency``, and ``neutral_mixed.py``'s ``Dnn``), so it's accumulated
    here even though this function has no ddt/momentum_source output for
    the self-collision case itself.

    Cross-pair collision_frequency accumulation matches collisions.cxx's
    own asymmetric ``collide()`` exactly: species1 gets ``nu_12`` directly,
    species2 gets ``nu_12 * (A1/A2) * N1/N2`` (mass/density-weighted, NOT
    ``nu_12`` itself -- ``m_a n_a nu_ab = m_b n_b nu_ba``) -- this is
    ``collide()``'s own ``nu2_contribution`` return value, previously
    discarded here.

    A single ``include_collisions`` flag gates every pair here (rather than
    hermes-3's own independently-toggled electron_electron/electron_ion/
    electron_neutral/ion_ion/ion_neutral/neutral_neutral options) --
    electron_neutral and ion_neutral default *off* and neutral_neutral
    defaults *on* in the real C++, but since every one of this project's own
    validation configs sets these explicitly anyway, bundling them behind
    one flag is a deliberate simplification, not an attempt to replicate
    hermes-3's exact defaults.
    """
    normalization = config.normalization
    electrons = [sp for sp in config.species_config if sp.is_electron]
    ions = [sp for sp in config.species_config if not sp.is_electron and sp.charge != 0.0]
    neutrals = [sp for sp in config.species_config if sp.charge == 0.0]

    for e in electrons:
        we = working[e.name]
        nu_ee = electron_electron_collision_frequency(we["T"], we["N"], normalization)
        we["collision_frequency"] = we["collision_frequency"] + nu_ee

    for ion in ions:
        wi = working[ion.name]
        nu_ii = ion_ion_collision_frequency(
            wi["T"], wi["N"], ion.AA, ion.charge, wi["T"], wi["N"], ion.AA, ion.charge,
            normalization,
        )
        wi["collision_frequency"] = wi["collision_frequency"] + nu_ii

    for n in neutrals:
        wn = working[n.name]
        nu_nn = neutral_neutral_collision_frequency(wn["T"], n.AA, wn["T"], n.AA, wn["N"], normalization)
        wn["collision_frequency"] = wn["collision_frequency"] + nu_nn

    for e in electrons:
        we = working[e.name]
        for ion in ions:
            wi = working[ion.name]
            nu_ei = electron_ion_collision_frequency(
                we["T"], we["N"], wi["T"], wi["N"], ion.charge, ion.AA, normalization,
            )
            mom_coeff = electron_ion_momentum_coefficient(ion.charge)
            nu2, mom_e, mom_i, en_e, en_i = collide(
                nu_ei, e.AA, ion.AA, we["N"], wi["N"],
                momentum_coefficient=mom_coeff,
                V1=we["V"], V2=wi["V"], T1=we["T"], T2=wi["T"],
                momentum_factor=config.collisions_momentum_factor,
                energy_factor=config.collisions_energy_factor,
            )
            we["collision_frequency"] = we["collision_frequency"] + nu_ei
            wi["collision_frequency"] = wi["collision_frequency"] + nu2
            we["momentum_source"] = we["momentum_source"] + mom_e
            we["energy_source"] = we["energy_source"] + en_e
            wi["momentum_source"] = wi["momentum_source"] + mom_i
            wi["energy_source"] = wi["energy_source"] + en_i

    for idx, ion1 in enumerate(ions):
        for ion2 in ions[idx + 1 :]:
            w1, w2 = working[ion1.name], working[ion2.name]
            nu_12 = ion_ion_collision_frequency(
                w1["T"], w1["N"], ion1.AA, ion1.charge, w2["T"], w2["N"], ion2.AA, ion2.charge,
                normalization,
            )
            nu2, mom_1, mom_2, en_1, en_2 = collide(
                nu_12, ion1.AA, ion2.AA, w1["N"], w2["N"],
                momentum_coefficient=1.0,
                V1=w1["V"], V2=w2["V"], T1=w1["T"], T2=w2["T"],
                momentum_factor=config.collisions_momentum_factor,
                energy_factor=config.collisions_energy_factor,
            )
            w1["collision_frequency"] = w1["collision_frequency"] + nu_12
            w2["collision_frequency"] = w2["collision_frequency"] + nu2
            w1["momentum_source"] = w1["momentum_source"] + mom_1
            w1["energy_source"] = w1["energy_source"] + en_1
            w2["momentum_source"] = w2["momentum_source"] + mom_2
            w2["energy_source"] = w2["energy_source"] + en_2

    for e in electrons:
        we = working[e.name]
        for n in neutrals:
            wn = working[n.name]
            nu_en = electron_neutral_collision_frequency(we["T"], wn["N"], normalization)
            nu2, mom_e, mom_n, en_e, en_n = collide(
                nu_en, e.AA, n.AA, we["N"], wn["N"],
                momentum_coefficient=1.0,
                V1=we["V"], V2=wn["V"], T1=we["T"], T2=wn["T"],
                momentum_factor=config.collisions_momentum_factor,
                energy_factor=config.collisions_energy_factor,
            )
            we["collision_frequency"] = we["collision_frequency"] + nu_en
            wn["collision_frequency"] = wn["collision_frequency"] + nu2
            we["momentum_source"] = we["momentum_source"] + mom_e
            we["energy_source"] = we["energy_source"] + en_e
            wn["momentum_source"] = wn["momentum_source"] + mom_n
            wn["energy_source"] = wn["energy_source"] + en_n

    for ion in ions:
        wi = working[ion.name]
        for n in neutrals:
            wn = working[n.name]
            nu_in = ion_neutral_collision_frequency(
                wi["T"], ion.AA, wn["T"], n.AA, wn["N"], normalization,
            )
            nu2, mom_i, mom_n, en_i, en_n = collide(
                nu_in, ion.AA, n.AA, wi["N"], wn["N"],
                momentum_coefficient=1.0,
                V1=wi["V"], V2=wn["V"], T1=wi["T"], T2=wn["T"],
                momentum_factor=config.collisions_momentum_factor,
                energy_factor=config.collisions_energy_factor,
            )
            wi["collision_frequency"] = wi["collision_frequency"] + nu_in
            wn["collision_frequency"] = wn["collision_frequency"] + nu2
            wi["momentum_source"] = wi["momentum_source"] + mom_i
            wi["energy_source"] = wi["energy_source"] + en_i
            wn["momentum_source"] = wn["momentum_source"] + mom_n
            wn["energy_source"] = wn["energy_source"] + en_n

    for idx, n1 in enumerate(neutrals):
        for n2 in neutrals[idx + 1 :]:
            w1, w2 = working[n1.name], working[n2.name]
            nu_12 = neutral_neutral_collision_frequency(
                w1["T"], n1.AA, w2["T"], n2.AA, w2["N"], normalization,
            )
            nu2, mom_1, mom_2, en_1, en_2 = collide(
                nu_12, n1.AA, n2.AA, w1["N"], w2["N"],
                momentum_coefficient=1.0,
                V1=w1["V"], V2=w2["V"], T1=w1["T"], T2=w2["T"],
                momentum_factor=config.collisions_momentum_factor,
                energy_factor=config.collisions_energy_factor,
            )
            w1["collision_frequency"] = w1["collision_frequency"] + nu_12
            w2["collision_frequency"] = w2["collision_frequency"] + nu2
            w1["momentum_source"] = w1["momentum_source"] + mom_1
            w1["energy_source"] = w1["energy_source"] + en_1
            w2["momentum_source"] = w2["momentum_source"] + mom_2
            w2["energy_source"] = w2["energy_source"] + en_2


def _apply_thermal_force(
    working: Working, config: RunConfig, geometry: Geometry, transform: FCITransform
) -> None:
    """thermal_force.cxx -- electron-ion (0.71 Z^2 n Grad_par(Te)) and
    ion-ion (light/heavy pairs only, AA<4 vs AA>10) parallel thermal force.
    Both toggles bundled behind ``include_thermal_force``, matching the
    ``include_collisions`` simplification (see its own docstring)."""
    electron = next((sp for sp in config.species_config if sp.is_electron), None)
    ions = [sp for sp in config.species_config if not sp.is_electron and sp.charge != 0.0]

    if electron is not None:
        we = working[electron.name]
        Te = we["T"]
        Te_up, Te_down = yup(Te, transform), ydown(Te, transform)
        grad_Te = grad_par(Te_up, Te_down, geometry.dy, geometry.g_22)
        for ion in ions:
            wi = working[ion.name]
            ion_force = electron_ion_thermal_force(wi["N"], ion.charge, grad_Te)
            wi["momentum_source"] = wi["momentum_source"] + ion_force
            we["momentum_source"] = we["momentum_source"] - ion_force

    for idx, sp1 in enumerate(ions):
        for sp2 in ions[idx + 1 :]:
            if sp1.AA < 4.0 and sp2.AA > 10.0:
                light, heavy = sp1, sp2
            elif sp2.AA < 4.0 and sp1.AA > 10.0:
                light, heavy = sp2, sp1
            else:
                continue  # neither fits the light/heavy pattern -- skip, matching thermal_force.cxx

            wl, wh = working[light.name], working[heavy.name]
            Ti_up, Ti_down = yup(wl["T"], transform), ydown(wl["T"], transform)
            grad_Ti = grad_par(Ti_up, Ti_down, geometry.dy, geometry.g_22)
            heavy_force = ion_ion_thermal_force(wh["N"], light.AA, heavy.AA, heavy.charge, grad_Ti)
            wh["momentum_source"] = wh["momentum_source"] + heavy_force
            wl["momentum_source"] = wl["momentum_source"] - heavy_force


def _apply_electron_viscosity(
    working: Working, config: RunConfig, geometry: Geometry, transform: FCITransform, fv_geometry: FVGeometry
) -> None:
    """electron_viscosity.cxx, parallel-only scope -- see physics/
    electron_viscosity.py. Requires collision_frequency (_apply_collisions
    must run first)."""
    electron = next((sp for sp in config.species_config if sp.is_electron), None)
    if electron is None:
        return
    we = working[electron.name]
    viscosity = _electron_viscosity(we["P"], we["V"], we["collision_frequency"], geometry, transform, fv_geometry)
    we["momentum_source"] = we["momentum_source"] + viscosity


def _apply_ion_viscosity(
    working: Working, config: RunConfig, geometry: Geometry, transform: FCITransform, fv_geometry: FVGeometry
) -> None:
    """ion_viscosity.cxx, parallel-only scope -- see physics/ion_viscosity.py.
    Applies to every charged, non-electron species. Requires
    collision_frequency (_apply_collisions must run first)."""
    for sp in config.species_config:
        if sp.is_electron or sp.charge == 0.0:
            continue
        w = working[sp.name]
        mom, en = _ion_viscosity(
            w["P"], w["V"], w["collision_frequency"], geometry, transform, fv_geometry,
            heating=config.ion_viscosity_heating,
        )
        w["momentum_source"] = w["momentum_source"] + mom
        w["energy_source"] = w["energy_source"] + en


_KAPPA_COEFFICIENT_ELECTRON = 3.16 / (2.0 ** 0.5)
_KAPPA_COEFFICIENT_NEUTRAL = 2.5
_KAPPA_COEFFICIENT_ION = 3.9


def _default_kappa_coefficient(sp) -> float:
    """evolve_pressure.cxx's ``identifySpeciesType(name)``-dispatched
    ``default_kappa`` (hermes_utils.hxx:33-42, evolve_pressure.cxx:191-210):
    ``name=="e"`` -> electron; ``name=="i"`` or name contains ``"+"`` ->
    ion; else -> neutral. This project doesn't dispatch by name string
    anywhere else, so this uses the equivalent partition already used
    throughout this module (electrons/ions/neutrals lists above)."""
    if sp.is_electron:
        return _KAPPA_COEFFICIENT_ELECTRON
    if sp.charge == 0.0:
        return _KAPPA_COEFFICIENT_NEUTRAL
    return _KAPPA_COEFFICIENT_ION


def _apply_thermal_conduction(
    working: Working, config: RunConfig, geometry: Geometry, transform: FCITransform
) -> None:
    """evolve_pressure.cxx's parallel heat conduction
    (``thermal_conduction=true``): ``kappa_par = kappa_coefficient * Pfloor *
    tau / AA``, ``tau = 1/collision_frequency`` -- stored into
    ``working[name]["kappa_par"]`` for ``_finally_pass`` to hand to
    ``evolve_pressure``. Must run after ``_apply_collisions`` (needs
    ``collision_frequency``), same ordering constraint as the viscosity
    terms.

    ``kappa_limit_alpha`` (real default ``-1.0`` = off, matching
    every real FCI/stellarator reference example -- see
    ``SpeciesConfig.kappa_limit_alpha``'s own docstring): a SOLPS-style
    flux limiter, ported from ``evolve_pressure.cxx:417-432`` verbatim --
    harmonic-averages the Spitzer-Harm heat flux (``kappa_par *
    Grad_par(T)``) against a free-streaming cap (``kappa_limit_alpha * N *
    T * sqrt(T/AA)``) by rescaling ``kappa_par`` itself:
    ``kappa_par /= 1 + |q_SH / max(q_fl, 1e-10)|``. Applied per-species,
    gated on the *unlimited* ``kappa_par`` computed just above (matching
    the C++'s own sequential mutation of the same variable). Uses
    ``working[name]["T"]``'s ``yup``/``ydown`` FCI slices directly (not a
    combined-field trick like the base ``kappa_par`` -- ``T`` already has
    real, independently-meaningful parallel structure from earlier in this
    same ``rhs()`` call, unlike the freshly-built ``collision_frequency``/
    ``tau`` the base term is combined from). Real C++ additionally applies
    a Neumann boundary condition and communicates the limited ``kappa_par``
    afterward; not reproduced here, matching this function's own base-term
    precedent of leaving ``kappa_par``'s boundary handling entirely to
    ``div_par_k_grad_par_mod``'s on-demand combined-field FCI
    interpolation (see this function's own earlier docstring paragraph).

    Unlike ``ion_viscosity.py``'s ``eta/Bxy`` (which needs separately-
    interpolated-factor overrides, since ``Bxy`` carries real, meaningful
    precomputed parallel slices that must not be rederived), ``kappa_par``
    here is combined *naively* -- ``collision_frequency`` (and hence
    ``tau``) is a fresh temporary built by ``_apply_collisions`` this same
    ``rhs()`` call, with no precomputed parallel slices of its own to
    propagate; hermes-3's own ``kappa_par.yup()`` is therefore a fresh,
    on-demand FCI interpolation of the *combined* ``kappa_par`` field, not
    a combination of independently-meaningful pre-sliced factors. Confirmed
    via direct hermes-3 instrumentation (comparing candidate interpolation
    strategies against hermes-3's own ``kappa_par.yup()``/``.ydown()`` at a
    real grid point): the naive combined-field interpolation matched
    exactly (to the last printed digit); separately interpolating
    Pfloor/tau first (the ion_viscosity-style fix, tried first here on the
    assumption it would generalize) did not.

    **Not ported**: the ``Apar_flutter`` magnetic-flutter correction (inert
    without ``Apar``, not in this project's scope yet).
    """
    for sp in config.species_config:
        if not sp.thermal_conduction:
            continue
        w = working[sp.name]
        kappa_coefficient = (
            sp.kappa_coefficient if sp.kappa_coefficient is not None
            else _default_kappa_coefficient(sp)
        )
        Pfloor = jnp.maximum(w["P"], 0.0)
        tau = 1.0 / jnp.maximum(w["collision_frequency"], 1e-10)
        kappa_par = kappa_coefficient * Pfloor * tau / sp.AA

        if sp.kappa_limit_alpha > 0.0:
            T_up = yup(w["T"], transform)
            T_down = ydown(w["T"], transform)
            q_sh = kappa_par * grad_par(T_up, T_down, geometry.dy, geometry.g_22)
            q_fl = sp.kappa_limit_alpha * w["N"] * w["T"] * jnp.sqrt(w["T"] / sp.AA)
            kappa_par = kappa_par / (1.0 + jnp.abs(q_sh / jnp.maximum(q_fl, 1e-10)))

        w["kappa_par"] = kappa_par


def build_thermal_conduction_diagonal(
    geometry: Geometry, transform: FCITransform, fv_geometry: FVGeometry, config: RunConfig,
) -> Callable[[State], State]:
    """Task #187 follow-up: an exact, analytic diag(d ddt(P)/d P) for just
    the parallel thermal-conduction term (``_apply_thermal_conduction`` /
    ``div_par_k_grad_par_mod``, gated per-species by
    ``SpeciesConfig.thermal_conduction``), for
    ``integrate/backward_euler.py``'s Jacobi preconditioner.

    Why this exists instead of the generic Hutchinson estimator
    (``_estimate_residual_diagonal``): a 6-probe stochastic diagonal
    estimate over a whole-RHS pipeline with O(1e5-1e6) degrees of freedom
    is extremely noisy, and was found -- on a real, spatially-varying
    (non-uniform) production-like state -- to make Newton/GMRES converge
    *worse* than no preconditioning at all, not just fail to help
    (confirmed via a local CPU repro: unpreconditioned baseline 77s for a
    segment that a Hutchinson-preconditioned run didn't finish in 15+
    minutes). Parallel heat conduction (Spitzer-Harm ``kappa_par ~
    T**2.5``) is specifically the term this project's own production runs
    identified as the practical stiffness driver behind the original
    ``thermal_conduction=true`` slowdown (see this module's and
    ``backward_euler.py``'s own docstrings) -- so rather than guess at the
    whole Jacobian's diagonal, this computes an EXACT closed-form diagonal
    for just that one term, cheaply (no JVP/autodiff at all, just the same
    algebra ``div_par_k_grad_par_mod`` itself uses) and without noise.

    Derivation: ``div_par_k_grad_par_mod(k, T)`` computes
    ``(flux_up - flux_down) / cellvolume`` with
    ``flux_up = 0.5*(k + k_up) * cellarea_yup * (T_up - T) / (dy*sqrt(g22_up))``
    (and the mirror-image ``flux_down``). Differentiating *only* the
    explicit, same-grid-point ``T`` dependence (i.e. treating ``k``,
    ``k_up``/``k_down``, and ``T_up``/``T_down`` as locally frozen -- the
    same "ignore neighbor coupling" approximation any diagonal/Jacobi
    preconditioner already makes) gives
    ``d(term)/dT = -[0.5*(k+k_up)*cellarea_yup/(dy*sqrt(g22_up))
                     + 0.5*(k+k_down)*cellarea_down/(dy*sqrt(g22_down))] / cellvolume``
    (negative -- correctly dissipative). ``evolve_pressure`` adds
    ``(2/3) * term`` to ``ddt(P)``, and ``T = P/N`` (``N`` also treated as
    locally frozen), so the final diagonal is
    ``(2/3) * d(term)/dT / N``.

    Returns a callable ``(state) -> State`` (same pytree structure as
    ``state``) that is exactly zero everywhere except each thermal-
    conducting species' own ``pressure`` leaf -- i.e. this preconditions
    *only* the term with concrete evidence of being the stiffness driver,
    and is a deliberate no-op (``inv_diag == 1``, see
    ``backward_euler._safe_reciprocal``) everywhere else, rather than
    guessing at terms with no such evidence.
    """
    species_with_conduction = tuple(sp for sp in config.species_config if sp.thermal_conduction)

    def diagonal(state: State) -> State:
        zero_like = jtu.tree_map(jnp.zeros_like, state)
        if not species_with_conduction:
            return zero_like

        working = _build_working_species(state, config)
        _resolve_closures(working, config)
        if config.include_collisions:
            _apply_collisions(working, config)
        _apply_thermal_conduction(working, config, geometry, transform)

        species_out = dict(zero_like["species"])
        for sp in species_with_conduction:
            w = working[sp.name]
            k = w["kappa_par"]
            k_up = yup(k, transform)
            k_down = ydown(k, transform)
            N = jnp.maximum(w["N"], 1e-10)

            # Mask each face's contribution at points where the
            # FCI map itself is untrustworthy (transform.forward/backward.
            # is_boundary, via fv_geometry.has_bndry_yup/ydown) -- matching
            # both the real RHS (div_par_k_grad_par_mod's own bndry_flux=
            # False masking, which evolve_pressure.py always passes) and
            # this function's own sibling build_thermal_conduction_
            # tridiagonal (which already masks bcoef_up/bcoef_down the same
            # way). Without this mask, an isolated field-line-tracer
            # sentinel anomaly (backward_xt_prime reading -1.0, the *inner*-
            # boundary sentinel, at an X-guard cell that should read the
            # outer sentinel like its neighbors) can make is_boundary_outer
            # come out False even though is_boundary is True there --
            # is_boundary alone (what has_bndry_ydown actually is) still
            # catches it, so masking here removes the bug. Unmasked, k_down
            # there is interpolated from a field line that lands on the
            # opposite (inner) side of the device, producing a diagonal
            # entry orders of magnitude larger than any other grid point's
            # that poisons the Newton-GMRES preconditioner right where the
            # real production run stalls/fails -- while the real ddt(P) at
            # that exact point is already correctly zero (a smooth,
            # unremarkable N/P/T profile there, no actual physics runaway)
            # -- so this was a preconditioner-only bug, not a genuine
            # physical instability.
            flux_up_term = 0.5 * (k + k_up) * fv_geometry.cellarea_yup / (geometry.dy * jnp.sqrt(fv_geometry.g_22_cell_yhigh))
            flux_down_term = 0.5 * (k + k_down) * fv_geometry.cellarea_ydown / (geometry.dy * jnp.sqrt(fv_geometry.g_22_cell_ylow))
            flux_up_term = jnp.where(fv_geometry.has_bndry_yup, 0.0, flux_up_term)
            flux_down_term = jnp.where(fv_geometry.has_bndry_ydown, 0.0, flux_down_term)

            d_dT = -(flux_up_term + flux_down_term) / fv_geometry.cellvolume
            d_dP = (2.0 / 3.0) * d_dT / N

            species_out[sp.name] = {**species_out[sp.name], "pressure": d_dP}

        return {**zero_like, "species": species_out}

    return diagonal


def build_thermal_conduction_tridiagonal(
    geometry: Geometry, transform: FCITransform, fv_geometry: FVGeometry, config: RunConfig,
) -> Callable[[State], dict[str, tuple[jnp.ndarray, jnp.ndarray]]]:
    """Task #197-#199 follow-up: a non-diagonal preconditioner for the
    parallel thermal-conduction term, keeping the y-neighbor coupling the
    diagonal-only estimator (``build_thermal_conduction_diagonal`` above)
    discards -- see ``operators/tridiag.py``'s own module docstring for why
    this is a bsting_lite-only mechanism (no real hermes-3 equivalent
    exists for FCI/3D-metric grids) and what approximation it makes
    (same-(x,z)-index y-coupling, not the true 16-tap FCI spread).

    Returns a callable ``(state) -> {species_name: (J_up, J_down)}`` giving
    the linearized off-diagonal Jacobian entries ``d(ddt(P)[y])/d(P[y+-1])``
    (already including the ``(2/3)/N`` factor and the ``1/cellvolume``
    normalization ``div_par_k_grad_par_mod`` itself uses, and already
    zeroed at y-boundaries via ``has_bndry_yup``/``has_bndry_ydown``) --
    everything ``apply_thermal_conduction_tridiagonal_preconditioner``
    needs to assemble the ``(I - dt*J)`` tridiagonal system for a specific
    ``dt`` without recomputing the physics. These don't depend on ``dt``,
    matching how the diagonal estimator's own ``diag_f`` is held fixed for
    a whole segment (see ``integrate/backward_euler.py``'s docstring on why
    that's safe) -- the diagonal entry ``J_diag = -(J_up + J_down)`` is
    derived at apply time rather than also returned, since it's implied.
    """
    species_with_conduction = tuple(sp for sp in config.species_config if sp.thermal_conduction)

    def coefficients(state: State) -> dict[str, tuple[jnp.ndarray, jnp.ndarray]]:
        if not species_with_conduction:
            return {}

        working = _build_working_species(state, config)
        _resolve_closures(working, config)
        if config.include_collisions:
            _apply_collisions(working, config)
        _apply_thermal_conduction(working, config, geometry, transform)

        out: dict[str, tuple[jnp.ndarray, jnp.ndarray]] = {}
        for sp in species_with_conduction:
            w = working[sp.name]
            k = w["kappa_par"]
            k_up = yup(k, transform)
            k_down = ydown(k, transform)
            N = jnp.maximum(w["N"], 1e-10)
            factor = (2.0 / 3.0) / (N * fv_geometry.cellvolume)

            bcoef_up = (
                0.5 * (k + k_up) * fv_geometry.cellarea_yup
                / (geometry.dy * jnp.sqrt(fv_geometry.g_22_cell_yhigh))
            )
            bcoef_down = (
                0.5 * (k + k_down) * fv_geometry.cellarea_ydown
                / (geometry.dy * jnp.sqrt(fv_geometry.g_22_cell_ylow))
            )
            bcoef_up = jnp.where(fv_geometry.has_bndry_yup, 0.0, bcoef_up)
            bcoef_down = jnp.where(fv_geometry.has_bndry_ydown, 0.0, bcoef_down)
            out[sp.name] = (factor * bcoef_up, factor * bcoef_down)
        return out

    return coefficients


def apply_thermal_conduction_tridiagonal_preconditioner(
    residual: State,
    coeffs: dict[str, tuple[jnp.ndarray, jnp.ndarray]],
    dt: jnp.ndarray,
) -> State:
    """Applies the non-diagonal (tridiagonal-along-y) preconditioner built
    from ``build_thermal_conduction_tridiagonal``'s coefficients to a
    residual state -- i.e. solves ``(I - dt*J) x = residual`` for each
    thermal-conducting species' ``pressure`` leaf, where ``J`` is the
    linearized (same-"treat-neighbors'-own-implicit-dependence-as-frozen"
    approximation the diagonal estimator also makes) parallel-conduction
    Jacobian. Every other leaf (species without conduction, density/
    momentum, vorticity, etc.) passes through unchanged -- same "no-op
    everywhere else" convention as the diagonal estimator.
    """
    species_out = dict(residual["species"])
    for name, (J_up, J_down) in coeffs.items():
        sub = -dt * J_down
        sup = -dt * J_up
        diag = 1.0 + dt * (J_up + J_down)
        rhs_p = residual["species"][name]["pressure"]
        solved = thomas_solve_along_y(sub, diag, sup, rhs_p)
        species_out[name] = {**species_out[name], "pressure": solved}
    return {**residual, "species": species_out}


def _neutral_ion_pairs(config: RunConfig) -> list[tuple]:
    """Every (neutral, ion) SpeciesConfig pair with matching AA -- this
    project's proxy for "same isotope" (species aren't labelled with an
    isotope letter the way hermes-3's ``h``/``d``/``t`` are)."""
    neutrals = [sp for sp in config.species_config if sp.charge == 0.0]
    ions = [sp for sp in config.species_config if not sp.is_electron and sp.charge != 0.0]
    return [(n, i) for n in neutrals for i in ions if i.AA == n.AA]


def _apply_ionisation(working: Working, config: RunConfig) -> None:
    """amjuel_hyd_ionisation.cxx: neutral + e -> ion + 2e, for every
    (neutral, ion) pair with matching AA. See physics/amjuel_hyd_
    ionisation.py and physics/amjuel_reaction.py's module docstrings for
    the four core channels and the electron quasineutrality/kinetic
    corrections applied here on top of them."""
    electron = next((sp for sp in config.species_config if sp.is_electron), None)
    if electron is None:
        return
    we = working[electron.name]
    for n, i in _neutral_ion_pairs(config):
        wn, wi = working[n.name], working[i.name]
        S, F, E, R_loss = amjuel_hyd_ionisation(
            we["N"], we["T"], wn["N"], wn["T"], wn["V"], n.AA, config.normalization,
            rate_multiplier=n.ionisation_rate_multiplier,
            radiation_multiplier=n.ionisation_radiation_multiplier,
        )
        wn["density_source"] = wn["density_source"] - S
        wi["density_source"] = wi["density_source"] + S
        dq = i.charge - n.charge
        we["density_source"] = we["density_source"] + dq * S
        we["energy_source"] = we["energy_source"] + 0.5 * electron.AA * dq * S * we["V"] ** 2

        wn["momentum_source"] = wn["momentum_source"] - F
        wi["momentum_source"] = wi["momentum_source"] + F
        wi["energy_source"] = wi["energy_source"] + 0.5 * i.AA * S * (wn["V"] - wi["V"]) ** 2

        wn["energy_source"] = wn["energy_source"] - E
        wi["energy_source"] = wi["energy_source"] + E

        we["energy_source"] = we["energy_source"] - R_loss


def _apply_recombination(working: Working, config: RunConfig) -> None:
    """amjuel_hyd_recombination.cxx: ion + e -> neutral, for every
    (neutral, ion) pair with matching AA."""
    electron = next((sp for sp in config.species_config if sp.is_electron), None)
    if electron is None:
        return
    we = working[electron.name]
    for n, i in _neutral_ion_pairs(config):
        wn, wi = working[n.name], working[i.name]
        S, F, E, R_loss = amjuel_hyd_recombination(
            we["N"], we["T"], wi["N"], wi["T"], wi["V"], i.AA, config.normalization,
            rate_multiplier=n.recombination_rate_multiplier,
            radiation_multiplier=n.recombination_radiation_multiplier,
        )
        wi["density_source"] = wi["density_source"] - S
        wn["density_source"] = wn["density_source"] + S
        dq = n.charge - i.charge
        we["density_source"] = we["density_source"] + dq * S
        we["energy_source"] = we["energy_source"] + 0.5 * electron.AA * dq * S * we["V"] ** 2

        wi["momentum_source"] = wi["momentum_source"] - F
        wn["momentum_source"] = wn["momentum_source"] + F
        wn["energy_source"] = wn["energy_source"] + 0.5 * n.AA * S * (wi["V"] - wn["V"]) ** 2

        wi["energy_source"] = wi["energy_source"] - E
        wn["energy_source"] = wn["energy_source"] + E

        we["energy_source"] = we["energy_source"] - R_loss


def _apply_charge_exchange(working: Working, config: RunConfig) -> None:
    """hydrogen_charge_exchange.cxx, same-isotope case only (h + h+ ->
    h+ + h) -- every (neutral, ion) pair with matching AA. No net particle
    transfer (see physics/hydrogen_charge_exchange.py's module docstring)."""
    for n, i in _neutral_ion_pairs(config):
        wn, wi = working[n.name], working[i.name]
        atom_mom, ion_mom, atom_rate, ion_rate = hydrogen_charge_exchange_same_isotope(
            wn["N"], wn["T"], wn["V"], n.AA, wi["N"], wi["T"], wi["V"], i.AA, config.normalization,
            rate_multiplier=n.charge_exchange_rate_multiplier,
            no_neutral_cx_mom_gain=config.charge_exchange_no_neutral_cx_mom_gain,
        )
        atom_en, ion_en = hydrogen_charge_exchange_same_isotope_energy(
            wn["N"], wn["T"], wn["V"], n.AA, wi["N"], wi["T"], wi["V"], i.AA, config.normalization,
            rate_multiplier=n.charge_exchange_rate_multiplier,
        )
        wn["momentum_source"] = wn["momentum_source"] + atom_mom
        wi["momentum_source"] = wi["momentum_source"] + ion_mom
        wn["energy_source"] = wn["energy_source"] + atom_en
        wi["energy_source"] = wi["energy_source"] + ion_en
        wn["collision_frequency"] = wn["collision_frequency"] + atom_rate
        wi["collision_frequency"] = wi["collision_frequency"] + ion_rate


def _apply_charge_exchange_cross_isotope(working: Working, config: RunConfig) -> None:
    """hydrogen_charge_exchange.cxx, cross-isotope case (e.g. h + d+ -> h+
    + d) -- see physics/hydrogen_charge_exchange.py::
    hydrogen_charge_exchange_cross_isotope's docstring. Applies the
    reaction for every ORDERED pair of distinct-AA (neutral, ion) groups
    (nA, iA) / (nB, iB): atom1=nA, ion1=iB, atom2=nB, ion2=iA -- matching
    real hermes-3 registering both "h + d+ -> h+ + d" and
    "d + h+ -> d+ + h" as separate components when multiple isotopes are
    present (this double loop with the ``nA.AA == nB.AA`` skip visits both
    orderings of every distinct-isotope pair, so both reactions are
    applied without double-registering anything). Also writes to
    collision_frequency (atom1=nA, ion1=iB), so -- like _apply_charge_
    exchange above -- must run before ion_viscosity/electron_viscosity/
    thermal_conduction."""
    pairs = _neutral_ion_pairs(config)
    for nA, iA in pairs:
        for nB, iB in pairs:
            if nA.AA == nB.AA:
                continue
            wnA, wiA = working[nA.name], working[iA.name]
            wnB, wiB = working[nB.name], working[iB.name]
            result = hydrogen_charge_exchange_cross_isotope(
                wnA["N"], wnA["T"], wnA["V"], nA.AA,
                wiB["N"], wiB["T"], wiB["V"], iB.AA,
                wnB["V"], wiA["V"],
                config.normalization,
                rate_multiplier=nA.charge_exchange_rate_multiplier,
                no_neutral_cx_mom_gain=config.charge_exchange_no_neutral_cx_mom_gain,
            )
            ds1, ms1, es1 = result["atom1"]
            ds2, ms2, es2 = result["ion1"]
            ds3, ms3, es3 = result["atom2"]
            ds4, ms4, es4 = result["ion2"]
            wnA["density_source"] = wnA["density_source"] + ds1
            wnA["momentum_source"] = wnA["momentum_source"] + ms1
            wnA["energy_source"] = wnA["energy_source"] + es1
            wiB["density_source"] = wiB["density_source"] + ds2
            wiB["momentum_source"] = wiB["momentum_source"] + ms2
            wiB["energy_source"] = wiB["energy_source"] + es2
            wnB["density_source"] = wnB["density_source"] + ds3
            wnB["momentum_source"] = wnB["momentum_source"] + ms3
            wnB["energy_source"] = wnB["energy_source"] + es3
            wiA["density_source"] = wiA["density_source"] + ds4
            wiA["momentum_source"] = wiA["momentum_source"] + ms4
            wiA["energy_source"] = wiA["energy_source"] + es4
            wnA["collision_frequency"] = wnA["collision_frequency"] + result["atom_rate"]
            wiB["collision_frequency"] = wiB["collision_frequency"] + result["ion_rate"]


def _apply_fixed_fraction_radiation(working: Working, config: RunConfig, geometry: Geometry) -> None:
    """fixed_fraction_radiation.hxx: one call per configured (curve,
    fraction) entry (``config.fixed_fraction_radiation``), each subtracting
    its own coronal-equilibrium radiated-power term from the electron
    energy_source -- see physics/fixed_fraction_radiation.py's own
    docstring. Independent of any SpeciesConfig.fixed_fraction species
    (real hermes-3 computes Ni=fraction*Ne internally here too)."""
    if not config.fixed_fraction_radiation:
        return
    electron = next((s for s in config.species_config if s.is_electron), None)
    we = working[electron.name]
    for entry in config.fixed_fraction_radiation:
        radiation = fixed_fraction_radiated_power(
            we["N"], we["T"], geometry.J, entry.curve, entry.fraction,
            config.normalization, multiplier=entry.multiplier,
        )
        we["energy_source"] = we["energy_source"] - radiation


def _apply_sheath_boundary(
    working: Working, config: RunConfig, transform: FCITransform, fv_geometry: FVGeometry,
    phi: jnp.ndarray | None,
) -> tuple[dict[str, dict[str, jnp.ndarray]], jnp.ndarray | None, jnp.ndarray | None]:
    """Returns ``(overrides, phi_up_corrected, phi_down_corrected)``.
    ``overrides`` is ``{species_name: {"Nlim_up_bndry": ..., ...}}`` -- the
    ``evolve_momentum`` ``*_bndry`` kwargs (pressure override consumed by
    evolve_momentum's own pressure_force term, not evolve_pressure -- see
    its signature). Ions and electrons both get an entry (see
    physics/sheath_boundary_parallel.py's own module docstring for the
    full phi-branch derivation this implements).

    ``phi`` selects which of sheath_boundary_parallel.cxx's two branches
    applies, exactly matching the real C++'s own ``IS_SET_NOBOUNDARY(state
    ["fields"]["phi"])`` check: ``None`` (no vorticity, or vorticity not
    yet solved this call) -> the zero-current branch (``zero_current_phi``,
    needs every ion species' own ``ion_sum_term`` contribution); an actual
    array (vorticity already solved phi earlier this same rhs() call) ->
    the free-boundary branch (``free_boundary_phisheath``, using phi's own
    real FCI-interpolated same-direction neighbor).

    ``phi_up_corrected``/``phi_down_corrected`` (only non-None when ``phi
    is not None``): the same boundary-corrected phi guard values real
    hermes-3 writes back into ``state["fields"]["phi"]``
    (``physics/sheath_boundary_parallel.py::free_boundary_phi_guard``) --
    full-shape arrays, natural ``yup``/``ydown`` everywhere except at
    boundary points. The caller must thread these into ``_apply_exb_drift``
    (its own ``Grad_par(phi)`` term needs them) and must call this function
    before ``_apply_exb_drift``, not after -- see this module's own
    docstring.
    """
    overrides: dict[str, dict[str, jnp.ndarray]] = {}
    electron = next((sp for sp in config.species_config if sp.is_electron), None)
    if electron is None:
        return overrides, None, None

    we = working[electron.name]
    # Real hermes-3's own SheathBoundaryParallel::transform() floors both
    # Ne and every Ni to >=0 at the point of use, before any Bohm-velocity/
    # ion_sum_term/boundary-value math touches them -- unlike
    # `_build_working_species`'s `jnp.abs(N)`-based `Nlim` (which targets
    # a different failure mode, a guard-cell overshoot poisoning V/T
    # ratios), this floors the density value itself, matching hermes-3's
    # `floor(x, 0.0)`.
    Ne, Te, Pe = jnp.maximum(we["N"], 0.0), we["T"], we["P"]
    Ne_up, Ne_down = yup(Ne, transform), ydown(Ne, transform)
    Te_up, Te_down = yup(Te, transform), ydown(Te, transform)
    Pe_up, Pe_down = yup(Pe, transform), ydown(Pe, transform)

    # The double-outer (`valid()==0`) O1 fallback -- see
    # sheath_boundary_parallel.py::limit_free's own docstring for the
    # derivation. Computed here unconditionally (not just inside the
    # `if phi is not None:` branch below) since every
    # ion_boundary_values/ion_sum_term call below needs it regardless of
    # whether vorticity is active.
    double_outer = transform.forward.is_boundary_outer & transform.backward.is_boundary_outer
    valid = ~double_outer

    ion_sum_fwd = jnp.zeros_like(Ne)
    ion_sum_bwd = jnp.zeros_like(Ne)

    for sp in config.species_config:
        if sp.is_electron or sp.charge == 0.0:
            continue
        w = working[sp.name]
        Ni, Ti, Pi, Vi = jnp.maximum(w["N"], 0.0), w["T"], w["P"], w["V"]
        Ni_up, Ni_down = yup(Ni, transform), ydown(Ni, transform)
        Ti_up, Ti_down = yup(Ti, transform), ydown(Ti, transform)
        Pi_up, Pi_down = yup(Pi, transform), ydown(Pi, transform)

        Ni_next_fwd, Pi_next_fwd, Vi_next_fwd = ion_boundary_values(
            +1.0, Ni, Ni_down, Ti, Ti_down, Pi, Pi_down, Vi, Ne, Ne_down, Te, Te_down,
            sp.charge, sp.AA, valid=valid,
        )
        Ni_next_bwd, Pi_next_bwd, Vi_next_bwd = ion_boundary_values(
            -1.0, Ni, Ni_up, Ti, Ti_up, Pi, Pi_up, Vi, Ne, Ne_up, Te, Te_up,
            sp.charge, sp.AA, valid=valid,
        )
        overrides[sp.name] = {
            "Nlim_up_bndry": Ni_next_fwd,
            "Nlim_down_bndry": Ni_next_bwd,
            "V_up_bndry": Vi_next_fwd,
            "V_down_bndry": Vi_next_bwd,
            "P_up_bndry": Pi_next_fwd,
            "P_down_bndry": Pi_next_bwd,
        }

        # Only needed for the zero-current phi branch below, but cheap
        # enough to always accumulate (avoids a second pass over species).
        ion_sum_fwd = ion_sum_fwd + ion_sum_term(
            Ni, Ni_down, Ti, Ti_down, Ne, Ne_down, Te, Te_down, sp.charge, sp.AA, valid=valid,
        )
        ion_sum_bwd = ion_sum_bwd + ion_sum_term(
            Ni, Ni_up, Ti, Ti_up, Ne, Ne_up, Te, Te_up, sp.charge, sp.AA, valid=valid,
        )

    Me = electron.AA
    Ge = 0.0  # real C++ default (secondary_electron_coef)
    wall_potential = 0.0  # real C++ default

    Ne_next_fwd = limit_free(Ne, Ne_down, valid)
    Ne_next_bwd = limit_free(Ne, Ne_up, valid)
    Te_next_fwd = limit_free(Te, Te_down, valid)
    Te_next_bwd = limit_free(Te, Te_up, valid)
    Pe_next_fwd = limit_free(Pe, Pe_down, valid)
    Pe_next_bwd = limit_free(Pe, Pe_up, valid)

    Te_sh_fwd = interpolate_sheath_o1(Te, Te_next_fwd)
    Te_sh_bwd = interpolate_sheath_o1(Te, Te_next_bwd)
    Ne_sh_fwd = interpolate_sheath_o1(Ne, Ne_next_fwd)
    Ne_sh_bwd = interpolate_sheath_o1(Ne, Ne_next_bwd)

    phi_up_corrected: jnp.ndarray | None = None
    phi_down_corrected: jnp.ndarray | None = None
    if phi is not None:
        phi_up, phi_down = yup(phi, transform), ydown(phi, transform)
        # Invariant: free_boundary_phi_guard must be applied only at
        # ``is_boundary_outer`` points, not every ``is_boundary`` point --
        # applying it more broadly (or missing the ``valid()==0`` O1
        # fallback below for points where forward AND backward traces
        # both exit through the outer wall at once, ``double_outer``)
        # breaks parity against real hermes-3. See ``fci/transform.py``'s
        # ``FCIMap.is_boundary_outer`` docstring for the derivation.
        phi_up_corrected = jnp.where(
            transform.forward.is_boundary_outer, free_boundary_phi_guard(phi, phi_up), phi_up,
        )
        phi_down_corrected = jnp.where(
            transform.backward.is_boundary_outer, free_boundary_phi_guard(phi, phi_down), phi_down,
        )
        # valid()==0 fallback (extrapolate_grad_o1 = 0 -> neumann_o1 just
        # copies phi's own value into the guard cell, no extrapolation).
        phi_up_corrected = jnp.where(double_outer, phi, phi_up_corrected)
        phi_down_corrected = jnp.where(double_outer, phi, phi_down_corrected)
        # phisheath (sheath_boundary_parallel.cxx:278-280) reads phi's guard
        # cell via interpolate_sheath_o1 AFTER neumann_o1 already mutated it
        # in place -- so it must read phi_up_corrected/phi_down_corrected
        # (the already-fixed guard), not the raw pre-correction phi_up/down.
        phisheath_raw_fwd = free_boundary_phisheath(phi, phi_up_corrected)
        phisheath_raw_bwd = free_boundary_phisheath(phi, phi_down_corrected)
    else:
        phisheath_raw_fwd = zero_current_phi(ion_sum_fwd, Te, Me, Ge, wall_potential)
        phisheath_raw_bwd = zero_current_phi(ion_sum_bwd, Te, Me, Ge, wall_potential)

    phisheath_fwd = apply_phi_wall_floor(phisheath_raw_fwd, wall_potential)
    phisheath_bwd = apply_phi_wall_floor(phisheath_raw_bwd, wall_potential)

    Ve_sheath_fwd = electron_velocity(+1.0, Te_sh_fwd, phisheath_fwd, wall_potential, Me, Ge)
    Ve_sheath_bwd = electron_velocity(-1.0, Te_sh_bwd, phisheath_bwd, wall_potential, Me, Ge)

    Ve_this = we["V"]
    overrides[electron.name] = {
        "Nlim_up_bndry": Ne_next_fwd,
        "Nlim_down_bndry": Ne_next_bwd,
        "V_up_bndry": dirichlet_o2(Ve_this, Ve_sheath_fwd),
        "V_down_bndry": dirichlet_o2(Ve_this, Ve_sheath_bwd),
        "P_up_bndry": Pe_next_fwd,
        "P_down_bndry": Pe_next_bwd,
    }

    heat_flux_fwd = electron_sheath_heat_flux(
        +1.0, Te_sh_fwd, Ne_sh_fwd, phisheath_fwd, wall_potential, Ve_sheath_fwd, Me,
        fv_geometry.cellarea_yup, fv_geometry.cellvolume, Ge,
    )
    heat_flux_bwd = electron_sheath_heat_flux(
        -1.0, Te_sh_bwd, Ne_sh_bwd, phisheath_bwd, wall_potential, Ve_sheath_bwd, Me,
        fv_geometry.cellarea_ydown, fv_geometry.cellvolume, Ge,
    )
    we["energy_source"] = (
        we["energy_source"]
        + jnp.where(transform.forward.is_boundary_outer, heat_flux_fwd, 0.0)
        + jnp.where(transform.backward.is_boundary_outer, heat_flux_bwd, 0.0)
    )

    return overrides, phi_up_corrected, phi_down_corrected


def _apply_target_recycling(
    working: Working,
    config: RunConfig,
    overrides: dict[str, dict[str, jnp.ndarray]],
    fv_geometry: FVGeometry,
) -> None:
    """recycling_fci.cxx, target-recycling branch only -- see
    physics/recycling.py's module docstring. Needs `overrides` (the
    sheath-consistent Ni_next/Vi_next boundary values `_apply_sheath_boundary`
    already computed for each ion species) -- must run after that call."""
    for n, i in _neutral_ion_pairs(config):
        if i.recycle_multiplier is None:
            continue
        ov = overrides.get(i.name)
        if ov is None:
            continue
        wi, wn = working[i.name], working[n.name]
        density_source, energy_source = target_recycling_source(
            wi["N"], wi["V"],
            ov["Nlim_up_bndry"], ov["V_up_bndry"],
            ov["Nlim_down_bndry"], ov["V_down_bndry"],
            fv_geometry, i.recycle_multiplier, i.recycle_energy_eV,
            config.normalization.Tnorm,
        )
        wn["density_source"] = wn["density_source"] + density_source
        wn["energy_source"] = wn["energy_source"] + energy_source


def _apply_electron_force_balance(
    working: Working, config: RunConfig, geometry: Geometry, transform: FCITransform
) -> None:
    electron = next((sp for sp in config.species_config if sp.is_electron), None)
    if electron is None:
        return
    we = working[electron.name]
    Pe_up, Pe_down = yup(we["P"], transform), ydown(we["P"], transform)
    Epar = electron_force_balance_epar(
        Pe_up, Pe_down, geometry.dy, geometry.g_22, we["N"],
        momentum_source_e=we["momentum_source"],
    )
    for sp in config.species_config:
        if sp.is_electron or sp.charge == 0.0:
            continue
        w = working[sp.name]
        w["momentum_source"] = w["momentum_source"] + electron_force_balance_ion_force(
            Epar, w["N"], sp.charge
        )


def _compute_fastest_wave(working: Working, config: RunConfig) -> jnp.ndarray | None:
    if not config.include_sound_speed:
        return None
    species_inputs = [
        {
            "AA": sp.AA,
            "is_electron": sp.is_electron,
            "pressure": working[sp.name]["P"],
            "density": working[sp.name]["N"],
            "temperature": working[sp.name]["T"],
        }
        for sp in config.species_config
    ]
    # temperature_floor=0.0 (real hermes-3's own default, sound_speed.cxx)
    # is fine there -- PVODE/CVODE differentiate this RHS by finite
    # differences, which never probes the exact knife-edge T=0 point. Here,
    # Kvaerno5's Newton/GMRES solve needs a true autodiff JVP: sqrt(T)'s
    # derivative is Inf at T=0 (e.g. an electron species with no [Pe]
    # initial condition starts at Te=0 exactly), and that Inf, multiplied
    # against the exactly-zero (v - v_up)/(v - v_down) terms in
    # evolve_momentum's div_par_fvv when the velocity IC is uniformly zero,
    # becomes Inf*0=NaN -- poisoning every species' momentum ddt tangent
    # and making every implicit step rejected regardless of step size.
    # A tiny positive floor
    # keeps sqrt's argument off the singularity without changing the
    # physical fastest_wave value anywhere it matters.
    _, fastest_wave = _sound_speed(species_inputs, temperature_floor=1e-10)
    return fastest_wave


def _apply_x_boundary_to_entry(entry: dict[str, jnp.ndarray], sp, geometry: Geometry) -> dict[str, jnp.ndarray]:
    """Guard-cell half of replicating real BOUT++'s solver-excludes-guard-
    cells design -- see ``physics/boundary_x.py::apply_x_boundary_to_ddt``'s
    own docstring for the full derivation. Only touches a field whose
    species actually has a declared boundary condition (``None`` means
    this project's existing "leave guard cells untouched" behaviour,
    unchanged); a species with no ``ddt`` at all for a field (not evolved)
    is already all-zero everywhere, which trivially still satisfies any
    zero-valued differentiated constraint, so this is always safe to call
    unconditionally on every species' ``entry``."""
    for field_key, bc in (("density", sp.density_bc), ("momentum", sp.momentum_bc), ("pressure", sp.pressure_bc)):
        if bc is None:
            continue
        inner, outer = bc
        entry[field_key] = apply_x_boundary_to_ddt(entry[field_key], geometry.dx, geometry.mxg, inner, outer)
    return entry


def _apply_disable_ddt_to_entry(entry: dict[str, jnp.ndarray], sp) -> dict[str, jnp.ndarray]:
    """MMS ``disable_ddt=`` (real evolve_density.cxx/evolve_pressure.cxx/
    evolve_momentum.cxx: ``ddt(N) = 0.0;`` etc., unconditionally, at the
    very end of ``finally()``) -- see SpeciesConfig.density_solution's
    docstring. Zeroes the WHOLE array (not just the interior), matching the
    real C++'s plain ``Field3D`` assignment; called before
    ``_apply_x_boundary_to_entry`` so a (rare, currently unused by any real
    MMS test) declared boundary condition still gets to track a disabled
    field's own guard cells afterwards."""
    if sp.density_disable_ddt:
        entry["density"] = jnp.zeros_like(entry["density"])
    if sp.momentum_disable_ddt:
        entry["momentum"] = jnp.zeros_like(entry["momentum"])
    if sp.pressure_disable_ddt:
        entry["pressure"] = jnp.zeros_like(entry["pressure"])
    return entry


def _finally_pass(
    working: Working,
    overrides: dict[str, dict[str, jnp.ndarray]],
    fastest_wave: jnp.ndarray | None,
    config: RunConfig,
    geometry: Geometry,
    transform: FCITransform,
    fv_geometry: FVGeometry,
    dagp_fv_factors: dict[str, jnp.ndarray] | None = None,
) -> State:
    dstate_species: dict[str, dict[str, jnp.ndarray]] = {}
    for sp in config.species_config:
        w = working[sp.name]
        N, V = w["N"], w["V"]
        zero = jnp.zeros_like(N)
        entry = {"density": zero, "momentum": zero, "pressure": zero}

        if sp.neutral_mixed:
            # Self-contained component -- replaces evolve_density/momentum/
            # pressure entirely for this species, see SpeciesConfig.
            # neutral_mixed's own docstring. temperature_floor_eV_normalized/
            # neutral_lmax are hermes-3's real defaults (0.1 eV, 0.1 m)
            # non-dimensionalized by *this run's* Tnorm/rho_s0 -- see
            # physics/neutral_mixed.py's module docstring and
            # test_neutral_mixed_curved_vs_hermes3.py, which validates this
            # exact non-dimensionalization.
            neutral_lmax_m = sp.neutral_mixed_lmax if sp.neutral_mixed_lmax is not None else 0.1
            ddt_N, ddt_NV, ddt_P = _neutral_mixed(
                N, w["NV"], w["P"], sp.AA, geometry, transform, fv_geometry, dagp_fv_factors,
                density_source=w["density_source"], momentum_source=w["momentum_source"],
                pressure_source=w["pressure_source"], energy_source=w["energy_source"],
                density_floor=sp.density_floor,
                temperature_floor_eV_normalized=0.1 / config.normalization.Tnorm,
                collision_frequency=w["collision_frequency"],
                neutral_lmax=neutral_lmax_m / config.normalization.rho_s0,
                neutral_conduction=sp.neutral_mixed_conduction,
                neutral_viscosity=sp.neutral_mixed_viscosity,
                use_finite_difference=sp.use_finite_difference,
                evolve_momentum=sp.neutral_mixed_evolve_momentum,
                isMMS=sp.neutral_mixed_isMMS,
            )
            entry = {"density": ddt_N, "momentum": ddt_NV, "pressure": ddt_P}
            entry = _apply_disable_ddt_to_entry(entry, sp)
            dstate_species[sp.name] = _apply_x_boundary_to_entry(entry, sp, geometry)
            continue

        # hermes-3's evolve_density/evolve_momentum/evolve_pressure all read a
        # *shared* state["fastest_wave"] when a sound_speed component is
        # present, but fall back to a *per-species* sqrt(T/AA) (that
        # species' own temperature/mass) when it isn't -- see
        # evolve_{density,momentum,pressure}.cxx's identical
        # `if (state.isSet("fastest_wave")) {...} else { fastest_wave =
        # sqrt(T / AA); }` pattern. Confirmed empirically: on
        # evolve_momentum_ny16 (no sound_speed component), using this
        # fallback instead of wave_speed=0 dropped the max abs diff in
        # ddt(NVh+) from 5.2e-6 to 4.0e-13.
        species_wave_speed = fastest_wave if fastest_wave is not None else jnp.sqrt(w["T"] / sp.AA)

        # Real hermes-3's own formula,
        # `pressure_floor = density_floor * (1./eV)` with `eV = Tnorm`
        # (evolve_density.cxx:54/evolve_momentum.cxx:44/evolve_pressure.
        # cxx:47) -- fully derived from density_floor/Tnorm, not itself a
        # BOUT.inp option, so computed once here rather than stored on
        # SpeciesConfig.
        species_pressure_floor = sp.density_floor / config.normalization.Tnorm

        if sp.evolve_density:
            ov = overrides.get(sp.name, {})
            entry["density"] = evolve_density(
                N, V, w["density_source"], transform, fv_geometry,
                wave_speed=species_wave_speed, dissipative=sp.dissipative,
                geometry=geometry, density_floor=sp.density_floor,
                low_n_diffuse_perp=sp.low_n_diffuse_perp,
                P=w["P"], pressure_floor=species_pressure_floor,
                low_p_diffuse_perp=sp.low_p_diffuse_perp,
                N_up_bndry=ov.get("Nlim_up_bndry"), N_down_bndry=ov.get("Nlim_down_bndry"),
                V_up_bndry=ov.get("V_up_bndry"), V_down_bndry=ov.get("V_down_bndry"),
            )

        if sp.evolve_momentum:
            ov = overrides.get(sp.name, {})
            entry["momentum"] = evolve_momentum(
                N, w["NV"], w["P"], sp.AA, geometry, transform,
                wave_speed=species_wave_speed, momentum_source=w["momentum_source"],
                density_floor=sp.density_floor, isMMS=sp.momentum_mms,
                low_n_diffuse_perp=sp.low_n_diffuse_perp,
                pressure_floor=species_pressure_floor,
                low_p_diffuse_perp=sp.low_p_diffuse_perp, **ov,
            )

        if sp.evolve_pressure:
            ov = overrides.get(sp.name, {})
            entry["pressure"] = evolve_pressure(
                N, w["P"], V, sp.AA, geometry, transform, fv_geometry,
                kappa_par=w.get("kappa_par"), kappa_par_up=w.get("kappa_par_up"),
                kappa_par_down=w.get("kappa_par_down"),
                wave_speed=species_wave_speed, source=w["pressure_source"], energy_source=w["energy_source"],
                density_floor=sp.density_floor, dissipative=sp.dissipative,
                low_n_diffuse_perp=sp.low_n_diffuse_perp,
                pressure_floor=species_pressure_floor,
                low_p_diffuse_perp=sp.low_p_diffuse_perp,
                pressure_floor_relax_rate=sp.pressure_floor_relax_rate,
                P_up_bndry=ov.get("P_up_bndry"), P_down_bndry=ov.get("P_down_bndry"),
                V_up_bndry=ov.get("V_up_bndry"), V_down_bndry=ov.get("V_down_bndry"),
                monotonic_thermal_conduction=sp.monotonic_thermal_conduction,
            )

        entry = _apply_disable_ddt_to_entry(entry, sp)
        dstate_species[sp.name] = _apply_x_boundary_to_entry(entry, sp, geometry)

    return {"species": dstate_species, "fields": {}}


def _apply_x_boundary_conditions(state: State, config: RunConfig, geometry: Geometry) -> State:
    """Set each species' density/momentum/pressure x guard cells per its
    ``SpeciesConfig.{density,momentum,pressure}_bc``, matching where
    BOUT++'s own Solver applies x boundary conditions -- before the physics
    model (here, ``_build_working_species``) ever reads them. A species
    field whose ``*_bc`` is ``None`` is left untouched (this project's
    behaviour before x boundary conditions existed at all -- see
    ``physics/boundary_x.py``)."""
    field_key_and_bc = (("density", "density_bc"), ("momentum", "momentum_bc"), ("pressure", "pressure_bc"))
    species_state = dict(state["species"])
    for sp in config.species_config:
        bcs = {field: getattr(sp, bc_attr) for field, bc_attr in field_key_and_bc}
        if all(bc is None for bc in bcs.values()):
            continue
        entry = dict(species_state[sp.name])
        for field, bc in bcs.items():
            if bc is None:
                continue
            inner, outer = bc
            entry[field] = apply_x_boundary(entry[field], geometry.dx, geometry.mxg, inner, outer)
        species_state[sp.name] = entry
    return {**state, "species": species_state}


def _resolve_phi_boundary_value(
    bc, working: Working, config: RunConfig, geometry: Geometry, side: str, state: State,
) -> jnp.ndarray | float:
    """Resolves one ``PhiBoundaryCondition`` (see its own docstring) to
    the actual per-point boundary-VALUE array/scalar ``solve_phi``'s
    ``dirichlet_value_inner``/``_outer`` need. ``side`` is ``"inner"``/
    ``"outer"`` -- selects which real grid column (``geometry.mxg`` or
    ``nx-geometry.mxg-1``) ``"sheath"`` mode z-averages Te from.

    ``"relax"`` mode reads the current value of the
    ``phi_boundary_inner``/``_outer`` auxiliary State field
    (``physics/state.py::add_phi_boundary_relax`` -- caller's
    responsibility to have added it, same contract as ``add_phi1`` for
    ``vorticity_laplacian_method="relax"``), broadcast to ``(1, ny, 1)`` to
    match ``"sheath"``'s own return shape. This value is used to solve
    `phi` THIS call; the NEW target for the NEXT call is computed AFTER
    the solve (from the just-solved `phi`'s own z-average at the boundary-
    adjacent column) and integrated forward via ``physics/vorticity.py::
    relax_phi_boundary_ddt`` in ``build_rhs``'s own ``rhs()`` body -- see
    there. This same staggered old-value-in/new-target-out pattern is
    already used by ``relax_potential.py``'s own ``phi1``.
    """
    if bc.mode == "zero":
        return 0.0
    if bc.mode == "sheath":
        electron = next((sp for sp in config.species_config if sp.is_electron), None)
        if electron is None:
            return 0.0
        nx = geometry.dx.shape[0]
        ix = geometry.mxg if side == "inner" else nx - geometry.mxg - 1
        Te_col = working[electron.name]["T"][ix : ix + 1]
        return sheath_phi_boundary_value(Te_col, electron.AA)
    if bc.mode == "relax":
        key = f"phi_boundary_{side}"
        value = state["fields"][key]
        return value[None, :, None]
    raise ValueError(f"Unknown PhiBoundaryCondition.mode={bc.mode!r}")


def build_rhs(
    geometry: Geometry,
    transform: FCITransform,
    fv_geometry: FVGeometry,
    config: RunConfig,
    dagp_fv_factors: dict[str, jnp.ndarray] | None = None,
    freeze_phi_gradient: bool = False,
) -> RHS:
    """Closes over geometry/transform/fv_geometry/config; returns a pure
    rhs(t, state, args). See module docstring for the exact two-pass
    ordering this composes.

    ``freeze_phi_gradient``: when True, every input
    fed into the vorticity Laplacian solve (``Vort``, ``pih``, the
    chebyshev warm-start ``x0``, and the phi boundary values) is wrapped in
    ``jax.lax.stop_gradient`` before being handed to ``solve_phi``. This
    produces a *different* (cheaper, approximate) rhs meant only for
    ``integrate/backward_euler.py``'s Jacobi-preconditioner diagonal
    estimate, never for the real Newton residual: that estimate only needs
    to be directionally useful (see ``_estimate_residual_diagonal``'s own
    docstring), so dropping the phi-coupling's contribution to it is an
    acceptable approximation, and it matters for a concrete reason --
    ``vorticity_laplacian_method="chebyshev"`` (the default) solves via a
    data-dependent ``jax.lax.while_loop`` (operators/laplacian.py's
    adaptive Chebyshev iteration), and ``jax.jvp`` propagates real tangent
    computation through every iteration of a dynamic while_loop it isn't
    told to ignore. Feeding it inputs with zero (stop_gradient'd) tangents
    lets JAX's autodiff machinery short-circuit that entirely (a literal
    ``ad.Zero`` tangent, not just a zero *value* -- propagated through
    control flow without executing the tangent branch), rather than
    tracing tangents through the whole adaptive solve on every one of the
    preconditioner's probe JVPs. Confirmed empirically to be the dominant
    cost: a real production run with ``precondition=true`` (before this
    fix) reached far *fewer* outputs in the same walltime than the
    unpreconditioned baseline it was meant to speed up."""

    # The vorticity Laplacian invert's operator depends only on static
    # geometry/vorticity_average_atomic_mass, never on the evolving state
    # -- so it's factored once here (closed over, same pattern as
    # geometry/fv_geometry themselves) rather than re-solved from scratch
    # every rhs() call. See physics/vorticity.py::solve_phi and
    # operators/laplacian.py::factorize_laplacian_per_plane's docstrings.
    # Only "dense" needs the large per-plane dense factorization; "banded"
    # needs its own (smaller) banded factorization instead; "chebyshev"/
    # "dense_fixed_krylov" need only the two eigenvalue-bound floats;
    # "relax" needs no closed-over Laplacian structure at all.
    vort_factorization = None
    vort_banded_factorization = None
    vort_chebyshev_lambda_min = None
    vort_chebyshev_lambda_max = None
    if config.include_vorticity:
        C = config.vorticity_average_atomic_mass / geometry.Bxy**2
        if config.vorticity_laplacian_method == "dense":
            vort_coeffs = build_laplacian_coeffs(geometry, C, all_terms=True, nonuniform=True)
            vort_factorization = factorize_laplacian_per_plane(vort_coeffs, geometry)
        elif config.vorticity_laplacian_method == "banded":
            vort_banded_factorization = factorize_laplacian_variational_banded(
                C, geometry, bandwidth=config.vorticity_banded_bandwidth,
            )
        elif config.vorticity_laplacian_method in ("chebyshev", "dense_fixed_krylov"):
            # Matrix-free, not the dense per-plane eigendecomposition --
            # that OOMs at this grid's per-plane size (nx*nz).
            vort_chebyshev_lambda_min, vort_chebyshev_lambda_max = compute_laplacian_eigenvalue_bounds_lanczos(
                C, geometry, geometry.dx.shape,
            )

    def _rhs_impl(
        t: float, state: State, args: Any,
        geometry: Geometry, transform: FCITransform,
        fv_geometry: FVGeometry, dagp_fv_factors: dict[str, jnp.ndarray] | None,
    ) -> State:
        # geometry/transform/fv_geometry/dagp_fv_factors are ordinary
        # parameters here (not build_rhs's closed-over ones -- see
        # RhsArgs's docstring above and the rhs() wrapper below for why),
        # so the rest of this body's references to those names resolve to
        # these parameters via normal Python argument binding.
        state = _apply_x_boundary_conditions(state, config, geometry)
        working = _build_working_species(state, config)

        # Closures/anomalous-diffusion/diamagnetic-drift outputs are
        # computed here but not consumed until _finally_pass at the end
        # of this function -- one of the longest live ranges in the
        # pipeline, so a useful jax.checkpoint seam to bound XLA's
        # buffer-assignment scope against.
        def _apply_early_terms(working: Working) -> Working:
            _resolve_closures(working, config)
            _apply_anomalous_diffusion(working, config, dagp_fv_factors, geometry.mxg, geometry)
            if config.drift.enable_diamagnetic_drift:
                _apply_diamagnetic_drift(working, config, geometry)
            return working

        working = jax.checkpoint(_apply_early_terms)(working)
        phi = None
        Vort = None
        if config.include_vorticity:
            # Everything inside _solve_vorticity_phi only reads
            # `working`/`state`, never mutates them, and produces exactly
            # two outputs (`phi`, `Vort`) the rest of the function needs --
            # a clean pure-function jax.checkpoint like _run_finally_pass
            # below, no working-threading needed. This is the
            # Laplacian-solve region, the single most expensive block per
            # call at production scale.
            def _solve_vorticity_phi(working: Working) -> tuple[jnp.ndarray, jnp.ndarray]:
                Vort = state["fields"]["vorticity"]
                phi_bc_inner_value = _resolve_phi_boundary_value(
                    config.vorticity_phi_boundary_inner, working, config, geometry, "inner", state,
                )
                phi_bc_outer_value = _resolve_phi_boundary_value(
                    config.vorticity_phi_boundary_outer, working, config, geometry, "outer", state,
                )
                if freeze_phi_gradient:
                    # See build_rhs's own docstring for why: this severs tangent
                    # propagation into solve_phi (a literal ad.Zero, not just a
                    # zero value) so jax.jvp doesn't trace through the adaptive
                    # Chebyshev solve's dynamic while_loop -- only meant for the
                    # preconditioner's diagonal-estimate probes, never the real
                    # Newton residual.
                    Vort = jax.lax.stop_gradient(Vort)
                    phi_bc_inner_value = jax.lax.stop_gradient(phi_bc_inner_value)
                    phi_bc_outer_value = jax.lax.stop_gradient(phi_bc_outer_value)
                if config.vorticity_laplacian_method == "relax":
                    # phi is a genuinely time-integrated State field here (task
                    # #71, physics/relax_potential.py) -- no solve at all, just
                    # read the current value back. diamagnetic_polarisation is
                    # handled by relax_potential_ddt_phi1's own extra term
                    # (assembled below), not the pi_hat trick the solve-based
                    # methods below use.
                    #
                    # phi1's own guard-cell *values* are reset here (Neumann(0),
                    # matching real hermes-3's own
                    # ``phi1.applyBoundary("neumann")`` before anything reads
                    # it) -- same protective role ``_apply_x_boundary_
                    # conditions`` already plays for N/NV/P at the top of this
                    # function. Needed because div_a_grad_perp_fv's own
                    # outermost-guard-row geometric factors are exactly zero
                    # (confirmed), producing a structural NaN there every call
                    # -- for N/NV/P this is harmless (reset every call before
                    # use, and the finite-volume stencil never reads that far a
                    # guard row anyway), but phi1 has no other reset, so
                    # without this the NaN would otherwise integrate into
                    # State and never get cleaned up.
                    phi1 = apply_x_boundary(
                        state["fields"]["phi1"], geometry.dx, geometry.mxg, _NEUMANN_0, _NEUMANN_0,
                    )
                    phi = phi1 / config.vorticity_lambda_2
                elif config.vorticity_laplacian_method == "banded":
                    pih = pi_hat(
                        [
                            (working[sp.name]["P"], sp.charge, sp.AA)
                            for sp in config.species_config
                            if sp.charge != 0.0
                        ],
                        config.vorticity_average_atomic_mass,
                    )
                    phi = solve_phi(
                        Vort, pih, geometry, config.vorticity_average_atomic_mass,
                        method="banded", banded_factorization=vort_banded_factorization,
                        dirichlet_value_inner=phi_bc_inner_value, dirichlet_value_outer=phi_bc_outer_value,
                    )
                elif config.vorticity_laplacian_method == "chebyshev":
                    pih = pi_hat(
                        [
                            (working[sp.name]["P"], sp.charge, sp.AA)
                            for sp in config.species_config
                            if sp.charge != 0.0
                        ],
                        config.vorticity_average_atomic_mass,
                    )
                    if freeze_phi_gradient:
                        # Chebyshev is the one method whose solve is a genuine
                        # data-dependent jax.lax.while_loop (operators/
                        # laplacian.py's adaptive iteration) -- the other
                        # methods (banded/dense/dense_fixed_krylov) are already
                        # static-length unrolled solves, so freezing their
                        # inputs would buy nothing and isn't done.
                        pih = jax.lax.stop_gradient(pih)
                    # Task #104/#110: warm-start x0 from the fast-relaxation
                    # phi_guess auxiliary State field (physics/state.py::
                    # add_phi_guess, seeded once at t=0 by config/loader.py::
                    # seed_chebyshev_warm_start), default on. solve_phi's x0 is
                    # forwarded directly into solve_laplacian_variational_
                    # chebyshev_adaptive, which solves in the phi_plus_pi frame
                    # (phi_plus_pi = phi + pi_hat_field) -- not solve_phi's own
                    # *physical*-phi return value -- so pih must be added back
                    # here or this would silently warm-start from the wrong
                    # value whenever pi_hat_field is non-negligible (confirmed
                    # non-negligible on real data during the original
                    # investigation).
                    chebyshev_x0 = None
                    phi_guess_prev = None
                    if config.vorticity_chebyshev_warm_start:
                        phi_guess_prev = state["fields"]["phi_guess"]
                        if freeze_phi_gradient:
                            phi_guess_prev = jax.lax.stop_gradient(phi_guess_prev)
                        chebyshev_x0 = phi_guess_prev + pih
                    phi = solve_phi(
                        Vort, pih, geometry, config.vorticity_average_atomic_mass,
                        method="chebyshev", chebyshev_lambda_min=vort_chebyshev_lambda_min,
                        chebyshev_lambda_max=vort_chebyshev_lambda_max,
                        chebyshev_chunk_degree=config.vorticity_chebyshev_chunk_degree,
                        chebyshev_max_degree=config.vorticity_chebyshev_max_degree,
                        chebyshev_tol=config.vorticity_chebyshev_tol, chebyshev_atol=config.vorticity_chebyshev_atol,
                        x0=chebyshev_x0,
                        dirichlet_value_inner=phi_bc_inner_value, dirichlet_value_outer=phi_bc_outer_value,
                    )
                elif config.vorticity_laplacian_method == "dense_fixed_krylov":
                    pih = pi_hat(
                        [
                            (working[sp.name]["P"], sp.charge, sp.AA)
                            for sp in config.species_config
                            if sp.charge != 0.0
                        ],
                        config.vorticity_average_atomic_mass,
                    )
                    phi = solve_phi(
                        Vort, pih, geometry, config.vorticity_average_atomic_mass,
                        method="dense_fixed_krylov", chebyshev_lambda_min=vort_chebyshev_lambda_min,
                        chebyshev_lambda_max=vort_chebyshev_lambda_max,
                        chebyshev_chunk_degree=config.vorticity_chebyshev_chunk_degree,
                        chebyshev_max_degree=config.vorticity_chebyshev_max_degree,
                        chebyshev_tol=config.vorticity_chebyshev_tol, chebyshev_atol=config.vorticity_chebyshev_atol,
                        dense_fixed_krylov_degree=config.vorticity_dense_fixed_krylov_degree,
                        dense_fixed_krylov_dim=config.vorticity_dense_fixed_krylov_dim,
                        dirichlet_value_inner=phi_bc_inner_value, dirichlet_value_outer=phi_bc_outer_value,
                    )
                elif config.vorticity_laplacian_method == "dense":
                    pih = pi_hat(
                        [
                            (working[sp.name]["P"], sp.charge, sp.AA)
                            for sp in config.species_config
                            if sp.charge != 0.0
                        ],
                        config.vorticity_average_atomic_mass,
                    )
                    phi = solve_phi(
                        Vort, pih, geometry, config.vorticity_average_atomic_mass,
                        factorization=vort_factorization,
                        tol=config.vorticity_gmres_tol, atol=config.vorticity_gmres_atol,
                        restart=config.vorticity_gmres_restart, maxiter=config.vorticity_gmres_maxiter,
                        dirichlet_value_inner=phi_bc_inner_value, dirichlet_value_outer=phi_bc_outer_value,
                    )
                else:
                    # RunConfig.validate() already rejects this at config-build
                    # time -- this is defense in depth for a RunConfig built
                    # without going through validate().
                    raise ValueError(
                        f"Unknown vorticity_laplacian_method={config.vorticity_laplacian_method!r}"
                    )
                return phi, Vort

            phi, Vort = jax.checkpoint(_solve_vorticity_phi)(working)
            overrides, phi_up_corrected, phi_down_corrected = ({}, None, None)
            sheath_boundary_applied = False
            if config.include_sheath_boundary_parallel:
                overrides, phi_up_corrected, phi_down_corrected = _apply_sheath_boundary(
                    working, config, transform, fv_geometry, phi,
                )
                sheath_boundary_applied = True
            _apply_exb_drift(
                working, config, geometry, transform, phi, phi_up_corrected, phi_down_corrected,
            )
        elif config.drift.enable_exb_drift:
            phi = state["fields"]["phi"]
            overrides, phi_up_corrected, phi_down_corrected = ({}, None, None)
            sheath_boundary_applied = False
            if config.include_sheath_boundary_parallel:
                overrides, phi_up_corrected, phi_down_corrected = _apply_sheath_boundary(
                    working, config, transform, fv_geometry, phi,
                )
                sheath_boundary_applied = True
            _apply_exb_drift(
                working, config, geometry, transform, phi, phi_up_corrected, phi_down_corrected,
            )
        else:
            overrides = {}
            sheath_boundary_applied = False
        divjdia_total = None
        divjextra_total = 0.0
        if config.include_vorticity:
            divjdia_total = _apply_vorticity_diamagnetic(working, config, geometry, phi)
            if config.include_sheath_closure:
                divjextra_total = _apply_sheath_closure(working, config, phi)
        # This span computes and holds onto many full-grid intermediates
        # per species (collision rates, atomic reaction rates,
        # viscosity/conduction fluxes) that only get consumed once, at
        # the end, by _finally_pass/_compute_fastest_wave below -- a
        # dominant contributor to _integrate_segment's compile-time
        # memory floor. jax.checkpoint here doesn't change any result,
        # only gives XLA's buffer-assignment a scope boundary to free
        # this block's own temporaries against. `working` must be
        # explicitly threaded in/out (reassigned, not mutated-and-
        # discarded) because jax.checkpoint traces its wrapped function
        # against a fresh pytree reconstruction of its input each call --
        # mutating that fresh copy in place is what every _apply_*
        # function does, but the mutated result only reaches the rest of
        # _rhs_impl via this call's return value.
        def _apply_middle_terms(working: Working) -> Working:
            if config.include_collisions:
                _apply_collisions(working, config)
            if config.include_thermal_force:
                _apply_thermal_force(working, config, geometry, transform)
            if config.include_ionisation:
                _apply_ionisation(working, config)
            if config.include_recombination:
                _apply_recombination(working, config)
            if config.include_charge_exchange:
                _apply_charge_exchange(working, config)
            if config.include_charge_exchange_cross_isotope:
                _apply_charge_exchange_cross_isotope(working, config)
            _apply_fixed_fraction_radiation(working, config, geometry)
            if config.include_electron_viscosity:
                _apply_electron_viscosity(working, config, geometry, transform, fv_geometry)
            if config.include_ion_viscosity:
                _apply_ion_viscosity(working, config, geometry, transform, fv_geometry)
            _apply_thermal_conduction(working, config, geometry, transform)
            return working

        working = jax.checkpoint(_apply_middle_terms)(working)
        if config.include_sheath_boundary_parallel and not sheath_boundary_applied:
            overrides, _, _ = _apply_sheath_boundary(working, config, transform, fv_geometry, phi)
        if config.include_target_recycling:
            _apply_target_recycling(working, config, overrides, fv_geometry)
        if config.include_electron_force_balance:
            _apply_electron_force_balance(working, config, geometry, transform)
        fastest_wave = _compute_fastest_wave(working, config)
        # _finally_pass is already a pure function (working/overrides/
        # fastest_wave in, dstate out, no mutation), so this needs no
        # functionalizing wrapper unlike the blocks above. It's the
        # single largest consumer of `working` (reads every species'
        # every field to assemble the final ddt State), so its own
        # internal intermediates are worth the same jax.checkpoint scope
        # boundary.
        #
        # config/geometry/transform/fv_geometry/dagp_fv_factors are
        # closed over here rather than passed as explicit jax.checkpoint
        # args: jax.checkpoint, unlike jax.jit, has no static_argnums
        # escape hatch, and `config` (a plain, unregistered RunConfig
        # dataclass) can't be flattened into abstract-array tracers.
        def _run_finally_pass(working: Working) -> State:
            return _finally_pass(
                working, overrides, fastest_wave, config, geometry, transform, fv_geometry, dagp_fv_factors,
            )

        dstate = jax.checkpoint(_run_finally_pass)(working)
        if config.include_vorticity:
            dstate["fields"]["vorticity"] = _compute_ddt_vorticity(
                working, config, geometry, transform, phi, Vort, divjdia_total, divjextra_total,
            )
            if config.vorticity_laplacian_method == "relax":
                if dagp_fv_factors is None:
                    raise ValueError(
                        "vorticity_laplacian_method='relax' needs dagp_fv_factors, "
                        "but none were given to build_rhs()"
                    )
                Bsq = geometry.Bxy**2
                C = config.vorticity_average_atomic_mass / Bsq
                charges_AAs_Ps = [
                    (sp.charge, sp.AA, working[sp.name]["P"])
                    for sp in config.species_config
                    if sp.charge != 0.0
                ]
                dstate["fields"]["phi1"] = relax_potential_ddt_phi1(
                    phi, Vort, C, dagp_fv_factors, config.vorticity_lambda_1,
                    charges_AAs_Ps, Bsq, geometry.dx, geometry.mxg,
                )
            elif (
                config.vorticity_laplacian_method == "chebyshev"
                and config.vorticity_chebyshev_warm_start
            ):
                # Task #104/#110: fast relaxation toward the exact
                # (physical) phi just solved above, so the NEXT rhs() call's
                # warm start (chebyshev_x0, above) starts closer to
                # converged instead of at zero. phi_guess_prev is in the
                # same physical-phi frame as `phi` itself (see the warm-
                # start setup above for the phi_plus_pi-frame conversion
                # detail).
                dstate["fields"]["phi_guess"] = (
                    (phi - phi_guess_prev) / _CHEBYSHEV_WARM_START_EPSILON
                )
            if (
                config.vorticity_phi_boundary_inner.mode == "relax"
                and config.vorticity_laplacian_method != "relax"
            ):
                bc = config.vorticity_phi_boundary_inner
                target = jnp.mean(phi[geometry.mxg], axis=-1)
                dstate["fields"]["phi_boundary_inner"] = relax_phi_boundary_ddt(
                    state["fields"]["phi_boundary_inner"], target, bc.relax_timescale,
                )
            if (
                config.vorticity_phi_boundary_outer.mode == "relax"
                and config.vorticity_laplacian_method != "relax"
            ):
                bc = config.vorticity_phi_boundary_outer
                nx = geometry.dx.shape[0]
                target = jnp.mean(phi[nx - geometry.mxg - 1], axis=-1)
                dstate["fields"]["phi_boundary_outer"] = relax_phi_boundary_ddt(
                    state["fields"]["phi_boundary_outer"], target, bc.relax_timescale,
                )
        elif phi is not None:
            # phi is a prescribed (not time-integrated) input here -- see
            # physics/drifts.py's module docstring -- so its own ddt is a
            # zero placeholder, purely to keep rhs()'s input/output pytree
            # structure identical (see assert_structure_preserved).
            dstate["fields"]["phi"] = jnp.zeros_like(phi)
        return dstate

    def rhs(t: float, state: State, args: Any) -> State:
        # Task #212 follow-up: see RhsArgs's own docstring. Only cli/run.py's
        # production path passes an RhsArgs -- every existing build_rhs(...)
        # call site across the parity/unit test suite passes args=None (or
        # something else entirely), so those keep calling _rhs_impl with
        # exactly the same geometry/transform/fv_geometry/dagp_fv_factors
        # build_rhs itself closed over, byte-for-byte the pre-existing
        # behavior.
        if isinstance(args, RhsArgs):
            return _rhs_impl(
                t, state, args, args.geometry, args.transform, args.fv_geometry, args.dagp_fv_factors,
            )
        return _rhs_impl(t, state, args, geometry, transform, fv_geometry, dagp_fv_factors)

    return rhs


def compute_phi_trajectory(geometry: Geometry, config: RunConfig, trajectory: State) -> jnp.ndarray:
    """Recomputes phi at every saved trajectory snapshot, shape ``(nt, nx,
    ny, nz)``.

    ``phi`` (when self-consistently solved via vorticity) is never part of
    the integrated ``State`` pytree -- see physics/state.py's module
    docstring -- so a saved trajectory (e.g. diffrax's ``sol.ys``) never
    carries it directly. This recovers it the same way ``build_rhs``'s
    ``rhs()`` does internally each call (``pi_hat`` + ``solve_phi``, with a
    once-built Laplacian factorization), just run once per saved snapshot
    instead of once per RHS evaluation -- not a re-derivation, the exact
    same solve. Only valid for a trajectory produced with
    ``config.include_vorticity=True``.
    """
    if config.vorticity_laplacian_method == "relax":
        # phi1 is already part of the integrated State here -- no solve
        # needed at all, just rescale the saved trajectory.
        return jnp.asarray(trajectory["fields"]["phi1"]) / config.vorticity_lambda_2

    Vort_traj = jnp.asarray(trajectory["fields"]["vorticity"])
    charged = [sp for sp in config.species_config if sp.charge != 0.0]
    pressures_traj = {sp.name: jnp.asarray(trajectory["species"][sp.name]["pressure"]) for sp in charged}

    C = config.vorticity_average_atomic_mass / geometry.Bxy**2
    factorization = None
    banded_factorization = None
    chebyshev_lambda_min = None
    chebyshev_lambda_max = None
    if config.vorticity_laplacian_method == "banded":
        banded_factorization = factorize_laplacian_variational_banded(
            C, geometry, bandwidth=config.vorticity_banded_bandwidth,
        )
    elif config.vorticity_laplacian_method in ("chebyshev", "dense_fixed_krylov"):
        # Matrix-free, not the dense per-plane eigendecomposition --
        # that OOMs at this grid's per-plane size (nx*nz).
        chebyshev_lambda_min, chebyshev_lambda_max = compute_laplacian_eigenvalue_bounds_lanczos(
            C, geometry, geometry.dx.shape,
        )
    else:
        vort_coeffs = build_laplacian_coeffs(geometry, C, all_terms=True, nonuniform=True)
        factorization = factorize_laplacian_per_plane(vort_coeffs, geometry)

    def _phi_at(Vort_t, pressures_t):
        pih = pi_hat(
            [(pressures_t[sp.name], sp.charge, sp.AA) for sp in charged],
            config.vorticity_average_atomic_mass,
        )
        if config.vorticity_laplacian_method == "banded":
            return solve_phi(
                Vort_t, pih, geometry, config.vorticity_average_atomic_mass,
                method="banded", banded_factorization=banded_factorization,
            )
        if config.vorticity_laplacian_method == "chebyshev":
            return solve_phi(
                Vort_t, pih, geometry, config.vorticity_average_atomic_mass,
                method="chebyshev", chebyshev_lambda_min=chebyshev_lambda_min,
                chebyshev_lambda_max=chebyshev_lambda_max,
                chebyshev_chunk_degree=config.vorticity_chebyshev_chunk_degree,
                chebyshev_max_degree=config.vorticity_chebyshev_max_degree,
                chebyshev_tol=config.vorticity_chebyshev_tol, chebyshev_atol=config.vorticity_chebyshev_atol,
            )
        if config.vorticity_laplacian_method == "dense_fixed_krylov":
            return solve_phi(
                Vort_t, pih, geometry, config.vorticity_average_atomic_mass,
                method="dense_fixed_krylov", chebyshev_lambda_min=chebyshev_lambda_min,
                chebyshev_lambda_max=chebyshev_lambda_max,
                chebyshev_chunk_degree=config.vorticity_chebyshev_chunk_degree,
                chebyshev_max_degree=config.vorticity_chebyshev_max_degree,
                chebyshev_tol=config.vorticity_chebyshev_tol, chebyshev_atol=config.vorticity_chebyshev_atol,
                dense_fixed_krylov_degree=config.vorticity_dense_fixed_krylov_degree,
                dense_fixed_krylov_dim=config.vorticity_dense_fixed_krylov_dim,
            )
        return solve_phi(
            Vort_t, pih, geometry, config.vorticity_average_atomic_mass,
            factorization=factorization,
            tol=config.vorticity_gmres_tol, atol=config.vorticity_gmres_atol,
            restart=config.vorticity_gmres_restart, maxiter=config.vorticity_gmres_maxiter,
        )

    return jax.vmap(_phi_at, in_axes=(0, 0))(Vort_traj, pressures_traj)


def compute_closure_species_trajectory(
    config: RunConfig, trajectory: State,
) -> tuple[dict[str, jnp.ndarray], dict[str, jnp.ndarray]]:
    """Recomputes density/velocity at every saved trajectory snapshot for
    species whose N and/or V are algebraic closures (``quasineutral``/
    ``zero_current``/``fixed_fraction``) rather than genuinely integrated --
    the same "not part of State, recompute for the dump" situation
    ``compute_phi_trajectory`` above already handles for phi, just never
    applied to these. A non-evolved field never gets a ddt, so the raw saved
    trajectory for e.g. a quasineutral+zero_current electron's "density"/
    "momentum" is frozen at its ``load_initial_state`` placeholder forever
    (0, or whatever IC was given) -- not the real, evolving physics value
    real hermes-3 itself dumps (its own ``state`` is rebuilt and the closure
    re-derived every ``rhs()`` call, so its dump always reflects the current
    derived value). Mirrors ``_resolve_closures`` exactly (same formulas,
    same species-list-order single-pass assumption -- see that function's
    own docstring), just vmapped over the saved-snapshot axis instead of run
    once per RHS evaluation.

    Returns ``(N_by_species, V_by_species)``, each a dict of ``(nt, nx, ny,
    nz)`` arrays for every species in ``config.species_config`` -- species
    with no closure just pass their raw trajectory value through unchanged,
    so callers don't need to special-case which species were actually
    affected.
    """
    electron = next((s for s in config.species_config if s.is_electron), None)

    def _at(N_by_species, V_by_species):
        N_out = dict(N_by_species)
        V_out = dict(V_by_species)
        for sp in config.species_config:
            if sp.fixed_fraction is not None:
                N_out[sp.name] = fixed_fraction_density(N_out[electron.name], sp.fixed_fraction)
            if sp.quasineutral:
                charge_density_other = sum(
                    (other.charge * N_out[other.name])
                    for other in config.species_config
                    if other.name != sp.name and other.charge != 0.0
                )
                N_out[sp.name] = quasineutral_density(charge_density_other, sp.charge)
            if sp.zero_current:
                current_other = sum(
                    (other.charge * N_out[other.name] * V_out[other.name])
                    for other in config.species_config
                    if other.name != sp.name and other.charge != 0.0
                )
                V_out[sp.name] = zero_current_velocity(current_other, N_out[sp.name], sp.charge)
        return N_out, V_out

    N_traj: dict[str, jnp.ndarray] = {}
    V_traj: dict[str, jnp.ndarray] = {}
    for sp in config.species_config:
        sp_traj = trajectory["species"][sp.name]
        N = jnp.asarray(sp_traj["density"])
        NV = jnp.asarray(sp_traj["momentum"])
        Nlim = jnp.maximum(jnp.abs(N), sp.density_floor)
        N_traj[sp.name] = N
        V_traj[sp.name] = NV / (sp.AA * Nlim)

    return jax.vmap(_at, in_axes=(0, 0))(N_traj, V_traj)


def compute_anomalous_energy_source_trajectory(
    config: RunConfig, geometry: Geometry, dagp_fv_factors: dict[str, jnp.ndarray] | None, trajectory: State,
) -> dict[str, jnp.ndarray]:
    """Recomputes each species' anomalous-diffusion (+ diamagnetic-drift, if
    enabled) contribution to ``energy_source`` at every saved trajectory
    snapshot -- the same "not part of ``State``, recompute for the dump"
    situation ``compute_phi_trajectory``/``compute_closure_species_
    trajectory`` above already handle, by calling the exact same production
    code path ``build_rhs``'s own ``_apply_early_terms`` uses
    (``_build_working_species``, ``_resolve_closures``,
    ``_apply_anomalous_diffusion``, optionally ``_apply_diamagnetic_drift``,
    in that order) once per saved snapshot instead of once per RHS
    evaluation. ``_resolve_closures`` matters here even for a species with
    no anomalous coefficients of its own: a quasineutral/zero_current
    species' ``N``/``V`` are frozen initial-condition placeholders in the
    raw trajectory (see ``compute_closure_species_trajectory``'s own
    docstring) until this runs, and ``_apply_anomalous_diffusion`` reads
    ``w["N"]`` for every species with a partner needing it (e.g. a
    quasineutral electron's ``N`` must equal the real ion density for its
    own anomalous term to be correct).

    Isolates ONLY these two terms' contribution to ``energy_source``
    (``working[sp]["energy_source"]`` starts at ``0.0`` in
    ``_build_working_species``, and nothing else is called here) -- NOT the
    full ``energy_source`` real hermes-3/bsting_lite's actual ``ddt(P)``
    sees, which also accumulates collisions/thermal_conduction/sheath/
    ionisation contributions from later passes in ``build_rhs`` this
    function deliberately does not call.

    Returns ``{species_name: (nt, nx, ny, nz) array}``, in bsting_lite's own
    normalized (code) units -- same convention as every other trajectory
    field; callers apply the usual pressure-rate physical conversion
    (``QE * Tnorm * Nnorm * Omega_ci``, matching every other pressure
    source term in this project, e.g. ``config/loader.py``'s
    ``_SOURCE_NORM["P"]``) themselves.
    """
    mxg = geometry.mxg

    def _at(state_t: State) -> dict[str, jnp.ndarray]:
        working = _build_working_species(state_t, config)
        _resolve_closures(working, config)
        _apply_anomalous_diffusion(working, config, dagp_fv_factors, mxg, geometry)
        if config.drift.enable_diamagnetic_drift:
            _apply_diamagnetic_drift(working, config, geometry)
        return {sp.name: working[sp.name]["energy_source"] for sp in config.species_config}

    return jax.vmap(_at)(trajectory)


def assert_structure_preserved(rhs: RHS, t: float, state: State, args: Any) -> None:
    """Debug-mode check: rhs must return the same pytree structure it was given.

    Catches "a physics term silently added/removed a state key" bugs early
    during porting -- call this in tests, not on the hot path.
    """
    dstate = rhs(t, state, args)
    assert jtu.tree_structure(state) == jtu.tree_structure(dstate), (
        "rhs() changed the State pytree structure: "
        f"{jtu.tree_structure(state)} != {jtu.tree_structure(dstate)}"
    )
