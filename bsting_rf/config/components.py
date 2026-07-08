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
