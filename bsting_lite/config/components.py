"""Maps hermes-3 ``[hermes] components=``/species ``type=`` string names
onto ``RunConfig``/``SpeciesConfig`` fields -- a plain lookup table, not a
dynamic-dispatch mechanism, consistent with this project's "fixed
composition, not a runtime pipeline" design decision (``config/
schema.py``'s own module docstring). Built directly from grepping every
real FCI/stellarator example's own BOUT.inp against every Yes/Partial row
in PARITY.md -- see that file for the full component-by-component
correctness/coverage record; this module is purely the name -> flag
mapping, not a re-statement of it.
"""

from __future__ import annotations

import re

# Per-species `type = ...` list entries -> SpeciesConfig boolean field name.
SPECIES_TYPE_FLAGS = {
    "evolve_density": "evolve_density",
    "evolve_momentum": "evolve_momentum",
    "evolve_pressure": "evolve_pressure",
    "quasineutral": "quasineutral",
    "zero_current": "zero_current",
    "neutral_mixed": "neutral_mixed",
    # anomalous_diffusion.cxx (2D z-averaged) vs anomalous_diffusion_3d.cxx
    # (below, SPECIES_TYPE_HANDLED_ELSEWHERE) are hermes-3's own two
    # distinct per-species component *choices* for the same anomalous_D/
    # chi/nu numbers -- physics/anomalous_diffusion.py, selected via
    # SpeciesConfig.anomalous_diffusion_z_averaged.
    "anomalous_diffusion": "anomalous_diffusion_z_averaged",
}

# type= entries recognized but handled via their own dedicated BOUT.inp
# keys (anomalous_D=/anomalous_chi=/anomalous_nu=), not a plain boolean
# field -- listed so they don't trip an "unknown component" error.
SPECIES_TYPE_HANDLED_ELSEWHERE = {"anomalous_diffusion_3d"}

# [hermes] components= entries -> RunConfig field name (dotted for a
# nested field, e.g. "drift.enable_diamagnetic_drift").
COMPONENT_FLAGS = {
    "collisions": "include_collisions",
    "sheath_boundary_parallel": "include_sheath_boundary_parallel",
    "sheath_closure": "include_sheath_closure",
    "electron_force_balance": "include_electron_force_balance",
    "sound_speed": "include_sound_speed",
    "thermal_force": "include_thermal_force",
    "ion_viscosity": "include_ion_viscosity",
    "electron_viscosity": "include_electron_viscosity",
    "diamagnetic_drift_fci": "drift.enable_diamagnetic_drift",
    "vorticity": "include_vorticity",
    "recycling_fci": "include_target_recycling",
    "recycling": "include_target_recycling",
}

_REACTION_RE = re.compile(r"^\s*(\S+)\s*\+\s*(\S+)\s*->\s*(\S+)(?:\s*\+\s*(\S+))?\s*$")


def classify_reaction_component(name: str) -> str | None:
    """Returns ``"ionisation"``/``"recombination"``/``"charge_exchange"``/
    ``None`` for a hermes-3 reaction-equation component name (e.g.
    ``"h + e -> h+ + 2e"``, confirmed real usage in
    ``tests/validation_runs/atomic_reactions_curved/data/BOUT.inp``).
    Patterns confirmed from source (``RegisterComponent<>`` strings in
    ``amjuel_hyd_ionisation.hxx``/``amjuel_hyd_recombination.hxx``/
    ``hydrogen_charge_exchange.hxx``)::

        ionisation:      "{neutral} + e -> {ion} + 2e"
        recombination:   "{ion} + e -> {neutral}"
        charge_exchange: "{neutral} + {ion} -> {ion} + {neutral}" (same-isotope only)

    Doesn't identify *which* species pair -- ``physics/rhs.py``'s own
    ``_neutral_ion_pairs`` already auto-discovers every matching-AA
    (neutral, ion) pair once the corresponding ``RunConfig.include_*``
    flag is set, so only the reaction *kind* needs classifying here.
    """
    m = _REACTION_RE.match(name)
    if not m:
        return None
    lhs1, lhs2, rhs1, rhs2 = m.groups()
    if lhs2 == "e":
        if rhs2 == "2e":
            return "ionisation"
        if rhs2 is None:
            return "recombination"
        return None
    if rhs2 is not None and "e" not in (lhs1, lhs2, rhs1, rhs2):
        return "charge_exchange"
    return None


REACTION_KIND_TO_FLAG = {
    "ionisation": "include_ionisation",
    "recombination": "include_recombination",
    "charge_exchange": "include_charge_exchange",
}

# Known-incompatible RunConfig-flag pairs -- a small, data-driven table
# (not a general dependency-solver), extensible as new physics is ported
# and turns out to conflict with something already there. Seeded with the
# one already found and documented in PARITY.md's Drifts & potential
# table; add a new tuple here, not a new mechanism, when the next one is
# found.
#
# Systematic audit (2026-07-09): real hermes-3's genuine incompatibilities
# come from `include/component.hxx`'s write-once Options tracking --
# `set()`/`setBoundary()` throw if a state key was already read via the
# "final"-marking accessors (`get<>()`/`IS_SET` mark both `final` and
# `final-domain`; `getNoBoundary<>()`/`IS_SET_NOBOUNDARY` mark only
# `final-domain`, which blocks a later `set()` but not a later
# `setBoundary()`) -- combined with `ComponentScheduler` always running
# every component's `transform()` before any `finally()`, regardless of
# list order. Grepped every ported component's real .cxx/.hxx source for
# these accessors against every shared `state["fields"][...]` /
# `state["species"][name][...]` key. Findings, beyond the already-known
# electron_force_balance/vorticity pair below:
#   - `recycling_fci.cxx::transform()` fully finalizes (`get<Field3D>()`)
#     the recycle-*from* species' density/velocity/temperature -- meaning
#     anything that still needs to `setBoundary()` those (i.e.
#     sheath_boundary_parallel) must run first. Already satisfied: this
#     project's fixed rhs.py order runs `_apply_sheath_boundary` before
#     `_apply_target_recycling` (see physics/rhs.py's own module
#     docstring), matching the real hermes-3 reference
#     (`recycling_target_ny32`'s BOUT.inp: `sheath_boundary_parallel,
#     recycling_fci`).
#   - `amjuel_reaction.hxx` (the shared machinery behind
#     amjuel_hyd_ionisation/recombination/hydrogen_charge_exchange) never
#     calls a "final"-marking accessor at all -- only `add()`/`subtract()`
#     on `*_source`/`collision_frequency` fields, and plain (non-final)
#     reads elsewhere. It creates no write-once constraint of its own, so
#     `reactions` composes safely regardless of where it's listed, as long
#     as the species it reacts have density/velocity/temperature/AA
#     already populated (an ordinary data-dependency, not a lock).
#     Confirmed by running a real combined hermes-3 reference (neutral_mixed
#     + collisions + vorticity + sheath_boundary_parallel +
#     diamagnetic_drift_fci + recycling_fci + reactions, listed in that
#     order) that completes with no `ComponentScheduler` exception -- see
#     `tests/validation_runs/combined_edge_physics_curved`.
#   - `electron_force_balance.cxx` finalizes (`IS_SET`) *every* species'
#     density in `state["species"]`, not just its own electron/ion pair --
#     so if it's ever combined with a neutral or extra ion species, it
#     must still be listed after anything that needs to `set()`/
#     `setBoundary()` *that* species' density too (not just h+/e's),
#     generalizing the existing sheath-before-electron_force_balance rule.
#   - `quasineutral.cxx`/`zero_current.cxx` (the electron closure
#     transport-emc3 actually uses, as opposed to this project's
#     fully-evolved-electron workaround for the vorticity runs) touch only
#     `species["density"/"charge"/"AA"]` and `species["velocity"]`
#     respectively -- neither reads or writes `fields["phi"]`, so unlike
#     electron_force_balance there is no structural reason they'd conflict
#     with vorticity. Not yet exercised together in any bsting_lite
#     validation run (every vorticity run so far fully evolves both
#     species instead) -- a real coverage gap, not a known incompatibility;
#     worth a future validation run since it's the electron closure real
#     hermes-3 stellarator/edge examples actually use.
#   - `ion_viscosity.cxx`'s unported perpendicular branch (`perpendicular =
#     true`, see PARITY.md's Collisions & viscosity table for why it's out
#     of scope) writes to `state["fields"]["DivJextra"]`, which couples to
#     vorticity's own vorticity-source terms in the real C++. Not a live
#     concern -- bsting_lite's `ion_viscosity.py` never exercises this branch
#     -- but flagged here so it isn't missed if perpendicular ion viscosity
#     is ever ported.
# None of the above rose to the level of a new `INCOMPATIBLE_FLAG_PAIRS`
# entry: they're either already satisfied by rhs.py's existing fixed
# order, or (amjuel_reaction) genuinely unconstrained, or (quasineutral/
# zero_current + vorticity) an untested-but-structurally-fine combination
# rather than a real conflict.
INCOMPATIBLE_FLAG_PAIRS: list[tuple[str, str, str]] = [
    (
        "include_electron_force_balance", "include_vorticity",
        "electron_force_balance and vorticity are mutually exclusive in real hermes-3: "
        "electron_force_balance.cxx throws if state['fields']['phi'] is already set, since "
        "it's an *alternative* closure for the parallel electric field, not a supplement to "
        "vorticity's self-consistent phi solve (see PARITY.md's Drifts & potential table).",
    ),
]


class IncompatibleComponentsError(ValueError):
    pass


def check_compatibility(run_config) -> None:
    """Raises ``IncompatibleComponentsError`` naming both conflicting
    flags if ``run_config`` has any pair from ``INCOMPATIBLE_FLAG_PAIRS``
    both set. Duck-typed on ``run_config`` (checked via ``getattr``)
    rather than importing ``RunConfig`` directly, to avoid a circular
    import with ``config/schema.py`` (which calls this from its own
    ``validate()`` method)."""
    for flag_a, flag_b, reason in INCOMPATIBLE_FLAG_PAIRS:
        if getattr(run_config, flag_a, False) and getattr(run_config, flag_b, False):
            raise IncompatibleComponentsError(
                f"Incompatible components: '{flag_a}' and '{flag_b}' cannot both be set. {reason}"
            )
