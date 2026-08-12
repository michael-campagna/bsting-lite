"""`[<species>] density_floor=` (real hermes-3 option,
evolve_density.cxx:44, `options["density_floor"].withDefault(1e-5)`) is
already a `SpeciesConfig.density_floor` dataclass field with the correct
default, but `config/loader.py` must actually parse it from the BOUT.inp
section -- otherwise a BOUT.inp setting it is silently a no-op, which
matters because raising this value is a real, faithful hermes-3 knob for
stabilizing a density runaway that `low_n_diffuse_perp` alone doesn't
otherwise catch.

This checks the wiring only (BOUT.inp value -> SpeciesConfig field) -- the
*physics* of density_floor (low_n_diffuse_perp's coefficient, the Nlim
ratio guards in rhs.py) is already exercised by every other test that uses
the 1e-5 default.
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
