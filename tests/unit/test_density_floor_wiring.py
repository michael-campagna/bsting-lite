"""Task #183: `[<species>] density_floor=` (real hermes-3 option,
evolve_density.cxx:44, `options["density_floor"].withDefault(1e-5)`) was
already a `SpeciesConfig.density_floor` dataclass field with the correct
default, but `config/loader.py` never actually parsed it from any BOUT.inp
section -- a BOUT.inp setting it was silently a no-op (found while
root-causing why `low_n_diffuse_perp` didn't stabilize a density runaway on
the "xpoint included" (orthofix) Helios grid; see PARITY.md's task #183
entry for the full investigation and the real GPU validation that raising
this value fixes that runaway).

This checks the wiring only (BOUT.inp value -> SpeciesConfig field) -- the
*physics* of density_floor (low_n_diffuse_perp's coefficient, the Nlim
ratio guards in rhs.py) is already exercised by every other test that uses
the 1e-5 default, and by the real production GPU run this task validated
against.
"""

from __future__ import annotations

from bsting_lite.config.loader import _build_species_config
from bsting_lite.config.normalization import Normalization

NORM = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)


def _species_section(**extra):
    return {
        "h+": {
            "type": "evolve_density",
            "AA": 1.0,
            "charge": 1.0,
            **extra,
        }
    }


def test_density_floor_defaults_when_unset():
    sp = _build_species_config("h+", _species_section(), NORM, None, None, None)
    assert sp.density_floor == 1e-5


def test_density_floor_parsed_from_bout_inp():
    sp = _build_species_config("h+", _species_section(density_floor=1e-3), NORM, None, None, None)
    assert sp.density_floor == 1e-3
