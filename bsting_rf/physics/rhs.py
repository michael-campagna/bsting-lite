"""The RHS: a fixed, direct composition of physics terms into dstate/dt.

Deliberately NOT a hermes-3/BOUT++-style dynamic component pipeline (see the
plan's RHS design note) -- but the *sequence and semantics* are still
transcribed directly from ``component_scheduler.cxx``, not invented:

    ComponentScheduler::transform(state):
        for c in components: c.transform(state)   # pass 1
        for c in components: c.finally(state)      # pass 2

Since bsting_rf's species/component set is static (fixed by ``RunConfig`` at
``build_rhs`` time, not parsed from a runtime string), this two-pass
structure becomes a fixed, unrolled Python sequence of calls to the already-
validated physics functions -- no registry, no dynamic dispatch, just plain
function calls building up a scratch ("working") dict per species. This
mirrors hermes-3's own shared, mutable ``Options state`` tree threaded
through every component call, except the "tree" here is a plain Python dict
built once per ``rhs()`` call and never touches the actual integrated
``State`` pytree until the very end.

Pass 1 ("transform"), in this fixed order (matching what
``[hermes] components = h+, e, collisions, sheath_boundary_parallel,
electron_force_balance`` expands to -- see component_scheduler.cxx):

    1. Each species' own evolve_density/evolve_momentum/evolve_pressure:
       read N/NV/P from the integrated State, derive V = NV/(AA*Nlim) and
       T = P/Nlim. (``_build_working_species``)
    2. Closures (quasineutral/zero_current): derive N or V for species that
       don't evolve them directly, from other species' already-resolved
       N/V. (``_resolve_closures``)
    3. anomalous_diffusion_3d: adds density/momentum/energy_source
       contributions per species. (``_apply_anomalous_diffusion``)
    4. collisions: iterates every electron-ion and ion-ion pair, adding
       momentum/energy_source contributions to both species in each pair.
       (``_apply_collisions``)
    5. sheath_boundary_parallel: computes the boundary-guard overrides
       (Ni_next/Pi_next/Vi_next) evolve_momentum needs at points where a
       field line leaves the domain. (``_apply_sheath_boundary``)
    6. electron_force_balance: computes Epar from the electron pressure
       gradient and applies the resulting force to every other charged
       species' momentum_source. (``_apply_electron_force_balance``)
    7. sound_speed: the collective fastest_wave every evolve_*'s Div_par_fvv/
       Div_par_mod dissipation term reads. (``_compute_fastest_wave``)

Pass 2 ("finally"), also in species order: evolve_density/momentum/pressure
compute the actual ddt(N)/ddt(NV)/ddt(P) using everything accumulated in
pass 1. (``_finally_pass``)

Not yet wired: thermal_conduction's kappa_par is not derived from the
collisions pass's frequencies here (this project's collide()-based collision
frequencies have not been validated end-to-end feeding kappa_par -- every
config with thermal_conduction=true validated so far fed kappa_par in
directly from a reference run's own diagnostic). ``SpeciesConfig.
thermal_conduction`` is accepted but currently has no effect; wiring it
properly is a follow-up once that specific combination is validated.
"""

from __future__ import annotations

from typing import Any, Callable

import jax.numpy as jnp
import jax.tree_util as jtu

from bsting_rf.config.schema import RunConfig
from bsting_rf.fci.transform import FCITransform, ydown, yup
from bsting_rf.grid.geometry import Geometry
from bsting_rf.operators.finite_volume import FVGeometry
from bsting_rf.physics.electron_force_balance import (
    electron_force_balance_epar,
    electron_force_balance_ion_force,
)
from bsting_rf.physics.evolve_density import evolve_density
from bsting_rf.physics.evolve_momentum import evolve_momentum
from bsting_rf.physics.evolve_pressure import evolve_pressure
from bsting_rf.physics.anomalous_diffusion_3d import anomalous_diffusion_3d
from bsting_rf.physics.collisions import (
    collide,
    electron_ion_collision_frequency,
    electron_ion_momentum_coefficient,
    ion_ion_collision_frequency,
)
from bsting_rf.physics.quasineutral import quasineutral_density
from bsting_rf.physics.sheath_boundary_parallel import ion_boundary_values
from bsting_rf.physics.sound_speed import sound_speed as _sound_speed
from bsting_rf.physics.state import State
from bsting_rf.physics.zero_current import zero_current_velocity

RHS = Callable[[float, State, Any], State]

WorkingSpecies = dict[str, Any]
Working = dict[str, WorkingSpecies]


def _build_working_species(state: State, config: RunConfig) -> Working:
    """Pass 1, step 1: each species' own N/NV/V/P/T. ``State`` always
    carries real (if unevolved, just pinned/placeholder) density/momentum/
    pressure arrays for every species -- see physics/state.py -- so these
    are always read directly and are never ``None``; only the ``evolve_*``
    flags (checked later, in ``_finally_pass``) decide whether a species
    actually gets a nonzero ddt for them. Closures (quasineutral/
    zero_current, next) may still override N/V below."""
    working: Working = {}
    for sp in config.species_config:
        sp_state = state["species"][sp.name]
        N, NV, P = sp_state["density"], sp_state["momentum"], sp_state["pressure"]
        Nlim = jnp.maximum(N, sp.density_floor)
        working[sp.name] = {
            "N": N,
            "NV": NV,
            "P": P,
            "V": NV / (sp.AA * Nlim),
            "T": P / Nlim,
            "density_source": 0.0,
            "momentum_source": 0.0,
            "energy_source": 0.0,
        }
    return working


def _resolve_closures(working: Working, config: RunConfig) -> None:
    """Pass 1, step 2: quasineutral/zero_current closures, from other
    species' N/V (from step 1, or a config error if those in turn also
    need a closure resolved from *this* species -- not supported, and not
    needed by any configuration validated so far: e.g. electrons under
    quasineutral+zero_current are resolved from ion species that evolve
    their own density/momentum directly)."""
    for sp in config.species_config:
        w = working[sp.name]
        if sp.quasineutral:
            charge_density_other = sum(
                (other.charge * working[other.name]["N"])
                for other in config.species_config
                if other.name != sp.name and other.charge != 0.0
            )
            w["N"] = quasineutral_density(charge_density_other, sp.charge)
            w["T"] = w["P"] / jnp.maximum(w["N"], sp.density_floor)

        if sp.zero_current:
            current_other = sum(
                (other.charge * working[other.name]["N"] * working[other.name]["V"])
                for other in config.species_config
                if other.name != sp.name and other.charge != 0.0
            )
            w["V"] = zero_current_velocity(current_other, w["N"], sp.charge)


def _apply_anomalous_diffusion(
    working: Working, config: RunConfig, dagp_fv_factors: dict[str, jnp.ndarray] | None
) -> None:
    for sp in config.species_config:
        if sp.anomalous_D is None and sp.anomalous_chi is None and sp.anomalous_nu is None:
            continue
        if dagp_fv_factors is None:
            raise ValueError(
                f"species '{sp.name}' has anomalous diffusion coefficients set but no "
                "dagp_fv_factors were given to build_rhs()"
            )
        w = working[sp.name]
        ds, ms, es = anomalous_diffusion_3d(
            w["N"], sp.AA, dagp_fv_factors, T=w["T"], V=w["V"],
            D=sp.anomalous_D, chi=sp.anomalous_chi, nu=sp.anomalous_nu,
        )
        w["density_source"] = w["density_source"] + ds
        w["momentum_source"] = w["momentum_source"] + ms
        w["energy_source"] = w["energy_source"] + es


def _apply_collisions(working: Working, config: RunConfig) -> None:
    """Electron-ion and ion-ion pairs (i<=j) -- self-collisions (i==j) are
    skipped since they only ever contribute a collision_frequency, never a
    momentum/energy exchange (collisions.cxx's own ``if (&species1 !=
    &species2)`` guard), and collision_frequency isn't consumed by anything
    in this pipeline yet (see module docstring's thermal_conduction note).
    electron-neutral/ion-neutral/neutral-neutral are not in scope -- see
    physics/collisions.py.
    """
    normalization = config.normalization
    electrons = [sp for sp in config.species_config if sp.is_electron]
    ions = [sp for sp in config.species_config if not sp.is_electron and sp.charge != 0.0]

    for e in electrons:
        we = working[e.name]
        for ion in ions:
            wi = working[ion.name]
            nu_ei = electron_ion_collision_frequency(
                we["T"], we["N"], wi["T"], wi["N"], ion.charge, ion.AA, normalization,
            )
            mom_coeff = electron_ion_momentum_coefficient(ion.charge)
            _, mom_e, mom_i, en_e, en_i = collide(
                nu_ei, e.AA, ion.AA, we["N"], wi["N"],
                momentum_coefficient=mom_coeff,
                V1=we["V"], V2=wi["V"], T1=we["T"], T2=wi["T"],
            )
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
            _, mom_1, mom_2, en_1, en_2 = collide(
                nu_12, ion1.AA, ion2.AA, w1["N"], w2["N"],
                momentum_coefficient=1.0,
                V1=w1["V"], V2=w2["V"], T1=w1["T"], T2=w2["T"],
            )
            w1["momentum_source"] = w1["momentum_source"] + mom_1
            w1["energy_source"] = w1["energy_source"] + en_1
            w2["momentum_source"] = w2["momentum_source"] + mom_2
            w2["energy_source"] = w2["energy_source"] + en_2


def _apply_sheath_boundary(
    working: Working, config: RunConfig, transform: FCITransform
) -> dict[str, dict[str, jnp.ndarray]]:
    """Returns {species_name: {"Nlim_up_bndry": ..., ...}} -- the
    ``evolve_momentum``/``evolve_pressure`` ``*_bndry`` kwargs (pressure
    override not wired into evolve_pressure yet -- see its signature; only
    evolve_momentum accepts P_up/down_bndry today)."""
    overrides: dict[str, dict[str, jnp.ndarray]] = {}
    electron = next((sp for sp in config.species_config if sp.is_electron), None)
    if electron is None:
        return overrides

    we = working[electron.name]
    Ne, Te = we["N"], we["T"]
    Ne_up, Ne_down = yup(Ne, transform), ydown(Ne, transform)
    Te_up, Te_down = yup(Te, transform), ydown(Te, transform)

    for sp in config.species_config:
        if sp.is_electron or sp.charge == 0.0:
            continue
        w = working[sp.name]
        Ni, Ti, Pi, Vi = w["N"], w["T"], w["P"], w["V"]
        Ni_up, Ni_down = yup(Ni, transform), ydown(Ni, transform)
        Ti_up, Ti_down = yup(Ti, transform), ydown(Ti, transform)
        Pi_up, Pi_down = yup(Pi, transform), ydown(Pi, transform)

        Ni_next_fwd, Pi_next_fwd, Vi_next_fwd = ion_boundary_values(
            +1.0, Ni, Ni_down, Ti, Ti_down, Pi, Pi_down, Vi, Ne, Ne_down, Te, Te_down,
            sp.charge, sp.AA,
        )
        Ni_next_bwd, Pi_next_bwd, Vi_next_bwd = ion_boundary_values(
            -1.0, Ni, Ni_up, Ti, Ti_up, Pi, Pi_up, Vi, Ne, Ne_up, Te, Te_up,
            sp.charge, sp.AA,
        )
        overrides[sp.name] = {
            "Nlim_up_bndry": Ni_next_fwd,
            "Nlim_down_bndry": Ni_next_bwd,
            "V_up_bndry": Vi_next_fwd,
            "V_down_bndry": Vi_next_bwd,
            "P_up_bndry": Pi_next_fwd,
            "P_down_bndry": Pi_next_bwd,
        }
    return overrides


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
    _, fastest_wave = _sound_speed(species_inputs)
    return fastest_wave


def _finally_pass(
    working: Working,
    overrides: dict[str, dict[str, jnp.ndarray]],
    fastest_wave: jnp.ndarray | None,
    config: RunConfig,
    geometry: Geometry,
    transform: FCITransform,
    fv_geometry: FVGeometry,
) -> State:
    dstate_species: dict[str, dict[str, jnp.ndarray]] = {}
    for sp in config.species_config:
        w = working[sp.name]
        N, V = w["N"], w["V"]
        zero = jnp.zeros_like(N)
        entry = {"density": zero, "momentum": zero, "pressure": zero}

        if sp.evolve_density:
            entry["density"] = evolve_density(
                N, V, w["density_source"], transform, fv_geometry,
                wave_speed=fastest_wave, dissipative=sp.dissipative,
            )

        if sp.evolve_momentum:
            ov = overrides.get(sp.name, {})
            entry["momentum"] = evolve_momentum(
                N, w["NV"], w["P"], sp.AA, geometry, transform,
                wave_speed=fastest_wave, momentum_source=w["momentum_source"],
                density_floor=sp.density_floor, **ov,
            )

        if sp.evolve_pressure:
            entry["pressure"] = evolve_pressure(
                N, w["P"], V, sp.AA, geometry, transform, fv_geometry,
                wave_speed=fastest_wave, energy_source=w["energy_source"],
                density_floor=sp.density_floor, dissipative=sp.dissipative,
            )

        dstate_species[sp.name] = entry

    return {"species": dstate_species, "fields": {}}


def build_rhs(
    geometry: Geometry,
    transform: FCITransform,
    fv_geometry: FVGeometry,
    config: RunConfig,
    dagp_fv_factors: dict[str, jnp.ndarray] | None = None,
) -> RHS:
    """Closes over geometry/transform/fv_geometry/config; returns a pure
    rhs(t, state, args). See module docstring for the exact two-pass
    ordering this composes."""

    def rhs(t: float, state: State, args: Any) -> State:
        working = _build_working_species(state, config)
        _resolve_closures(working, config)
        _apply_anomalous_diffusion(working, config, dagp_fv_factors)
        if config.include_collisions:
            _apply_collisions(working, config)
        overrides = {}
        if config.include_sheath_boundary_parallel:
            overrides = _apply_sheath_boundary(working, config, transform)
        if config.include_electron_force_balance:
            _apply_electron_force_balance(working, config, geometry, transform)
        fastest_wave = _compute_fastest_wave(working, config)
        return _finally_pass(working, overrides, fastest_wave, config, geometry, transform, fv_geometry)

    return rhs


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
