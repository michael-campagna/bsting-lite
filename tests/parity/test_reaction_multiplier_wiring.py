"""Tier-1 (analytic) self-consistency check for task #178's systematic
audit: several BOUT.inp options (`K_iz_multiplier`/`R_ex_multiplier`,
`K_rec_multiplier`/`R_rec_multiplier`, `K_cx_multiplier`,
`no_neutral_cx_mom_gain`, `[collisions] momentum_factor`/`energy_factor`)
were found to already be implemented as keyword arguments inside
physics/amjuel_hyd_ionisation.py, amjuel_hyd_recombination.py,
hydrogen_charge_exchange.py, and collisions.py -- but never actually
wired from SpeciesConfig/RunConfig at any physics/rhs.py call site, so a
BOUT.inp setting them was silently a no-op. Fixed by threading
SpeciesConfig.{ionisation,recombination,charge_exchange}_*_multiplier and
RunConfig.{charge_exchange_no_neutral_cx_mom_gain,collisions_momentum_
factor,collisions_energy_factor} through to physics/rhs.py's
_apply_ionisation/_apply_recombination/_apply_charge_exchange(_cross_
isotope)/_apply_collisions.

None of these options are set by any real FCI/stellarator example (see
PARITY.md's task #178 entry), so there is no real hermes-3 reference run
to validate the *formulas* against -- they were already validated
end-to-end at multiplier=1.0/no_neutral_cx_mom_gain=False (every other
test in this directory). What this file checks is narrower and purely
mechanical: that changing the SpeciesConfig/RunConfig field actually
changes physics/rhs.py's output, by exactly the amount the already-
validated underlying function itself predicts when called directly with
the same multiplier -- i.e. that the wiring itself is correct, not the
math (which was correct all along).
"""

from __future__ import annotations

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.config.schema import RunConfig, SolverConfig, SpeciesConfig
from bsting_lite.physics.amjuel_hyd_ionisation import amjuel_hyd_ionisation
from bsting_lite.physics.amjuel_hyd_recombination import amjuel_hyd_recombination
from bsting_lite.physics.hydrogen_charge_exchange import (
    hydrogen_charge_exchange_cross_isotope,
    hydrogen_charge_exchange_same_isotope,
    hydrogen_charge_exchange_same_isotope_energy,
)
from bsting_lite.physics.collisions import collide
from bsting_lite.physics.rhs import (
    _apply_charge_exchange,
    _apply_charge_exchange_cross_isotope,
    _apply_collisions,
    _apply_ionisation,
    _apply_recombination,
)

NORM = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
rng = np.random.default_rng(0)
SHAPE = (4, 3, 2)


def _rand(low, high):
    return rng.uniform(low, high, size=SHAPE)


def _base_species(**overrides):
    defaults = dict(evolve_density=True, evolve_momentum=True, evolve_pressure=True)
    defaults.update(overrides)
    return defaults


def _working(N, T, V):
    z = np.zeros(SHAPE)
    return {"N": N, "T": T, "V": V, "density_source": z.copy(), "momentum_source": z.copy(),
            "energy_source": z.copy(), "collision_frequency": z.copy()}


def _config(species_config, **flags):
    return RunConfig(
        grid_file="unused", normalization=NORM, solver=SolverConfig(),
        species_config=species_config, **flags,
    )


def test_ionisation_multiplier_wiring():
    Ne, Te, Nh, Th, Vh = _rand(1, 3), _rand(1, 3), _rand(1, 3), _rand(1, 3), _rand(-1, 1)
    species = (
        SpeciesConfig(name="e", charge=-1.0, AA=1.0 / 1836.0, is_electron=True, **_base_species()),
        SpeciesConfig(name="h", charge=0.0, AA=1.0, **_base_species()),
        SpeciesConfig(name="h+", charge=1.0, AA=1.0, **_base_species(),
                      ionisation_rate_multiplier=2.5, ionisation_radiation_multiplier=0.4),
    )
    # multiplier keys live on the NEUTRAL atom species ("h"), not the ion --
    # confirmed from amjuel_hyd_ionisation.hxx (alloptions[{Isotope}], the
    # atom's own letter). Re-declare with the multiplier on "h" instead.
    species = (
        species[0],
        SpeciesConfig(name="h", charge=0.0, AA=1.0, **_base_species(),
                      ionisation_rate_multiplier=2.5, ionisation_radiation_multiplier=0.4),
        SpeciesConfig(name="h+", charge=1.0, AA=1.0, **_base_species()),
    )
    config_scaled = _config(species, include_ionisation=True)
    config_default = _config(
        tuple(SpeciesConfig(**{**sp.__dict__, "ionisation_rate_multiplier": 1.0,
                                "ionisation_radiation_multiplier": 1.0}) for sp in species),
        include_ionisation=True,
    )

    working_scaled = {"e": _working(Ne, Te, np.zeros(SHAPE)), "h": _working(Nh, Th, Vh),
                       "h+": _working(Nh * 0.5, Th, Vh)}
    working_default = {"e": _working(Ne, Te, np.zeros(SHAPE)), "h": _working(Nh, Th, Vh),
                        "h+": _working(Nh * 0.5, Th, Vh)}

    _apply_ionisation(working_scaled, config_scaled)
    _apply_ionisation(working_default, config_default)

    S, F, E, R_loss = amjuel_hyd_ionisation(
        Ne, Te, Nh, Th, Vh, AA=1.0, normalization=NORM,
        rate_multiplier=2.5, radiation_multiplier=0.4,
    )
    S0, F0, E0, R0 = amjuel_hyd_ionisation(Ne, Te, Nh, Th, Vh, AA=1.0, normalization=NORM)

    np.testing.assert_allclose(
        working_scaled["h"]["density_source"] - working_default["h"]["density_source"],
        -(S - S0), rtol=1e-12,
    )
    np.testing.assert_allclose(
        working_scaled["h+"]["density_source"] - working_default["h+"]["density_source"],
        (S - S0), rtol=1e-12,
    )
    np.testing.assert_allclose(
        working_scaled["e"]["energy_source"] - working_default["e"]["energy_source"],
        -(R_loss - R0), rtol=1e-12,
    )


def test_recombination_multiplier_wiring():
    Ne, Te = _rand(1, 3), _rand(1, 3)
    Nhp, Thp, Vhp = _rand(1, 3), _rand(1, 3), _rand(-1, 1)
    species = (
        SpeciesConfig(name="e", charge=-1.0, AA=1.0 / 1836.0, is_electron=True, **_base_species()),
        SpeciesConfig(name="h", charge=0.0, AA=1.0, **_base_species(),
                      recombination_rate_multiplier=3.0, recombination_radiation_multiplier=0.2),
        SpeciesConfig(name="h+", charge=1.0, AA=1.0, **_base_species()),
    )
    config_scaled = _config(species, include_recombination=True)
    config_default = _config(
        tuple(SpeciesConfig(**{**sp.__dict__, "recombination_rate_multiplier": 1.0,
                                "recombination_radiation_multiplier": 1.0}) for sp in species),
        include_recombination=True,
    )

    working_scaled = {"e": _working(Ne, Te, np.zeros(SHAPE)), "h": _working(Nhp * 0.7, Thp, Vhp),
                       "h+": _working(Nhp, Thp, Vhp)}
    working_default = {"e": _working(Ne, Te, np.zeros(SHAPE)), "h": _working(Nhp * 0.7, Thp, Vhp),
                        "h+": _working(Nhp, Thp, Vhp)}

    _apply_recombination(working_scaled, config_scaled)
    _apply_recombination(working_default, config_default)

    S, F, E, R_loss = amjuel_hyd_recombination(
        Ne, Te, Nhp, Thp, Vhp, AA=1.0, normalization=NORM,
        rate_multiplier=3.0, radiation_multiplier=0.2,
    )
    S0, F0, E0, R0 = amjuel_hyd_recombination(Ne, Te, Nhp, Thp, Vhp, AA=1.0, normalization=NORM)

    np.testing.assert_allclose(
        working_scaled["h+"]["density_source"] - working_default["h+"]["density_source"],
        -(S - S0), rtol=1e-12,
    )
    np.testing.assert_allclose(
        working_scaled["h"]["density_source"] - working_default["h"]["density_source"],
        (S - S0), rtol=1e-12,
    )


def test_charge_exchange_multiplier_and_mom_gain_wiring():
    Nh, Th, Vh = _rand(1, 3), _rand(1, 3), _rand(-1, 1)
    Nhp, Thp, Vhp = _rand(1, 3), _rand(1, 3), _rand(-1, 1)
    species = (
        SpeciesConfig(name="h", charge=0.0, AA=1.0, **_base_species(), charge_exchange_rate_multiplier=1.7),
        SpeciesConfig(name="h+", charge=1.0, AA=1.0, **_base_species()),
    )
    config_scaled = _config(species, include_charge_exchange=True,
                             charge_exchange_no_neutral_cx_mom_gain=True)
    config_default = _config(
        tuple(SpeciesConfig(**{**sp.__dict__, "charge_exchange_rate_multiplier": 1.0}) for sp in species),
        include_charge_exchange=True, charge_exchange_no_neutral_cx_mom_gain=False,
    )

    working_scaled = {"h": _working(Nh, Th, Vh), "h+": _working(Nhp, Thp, Vhp)}
    working_default = {"h": _working(Nh, Th, Vh), "h+": _working(Nhp, Thp, Vhp)}

    _apply_charge_exchange(working_scaled, config_scaled)
    _apply_charge_exchange(working_default, config_default)

    atom_mom, ion_mom, atom_rate, ion_rate = hydrogen_charge_exchange_same_isotope(
        Nh, Th, Vh, 1.0, Nhp, Thp, Vhp, 1.0, NORM, rate_multiplier=1.7, no_neutral_cx_mom_gain=True,
    )
    atom_mom0, ion_mom0, _, _ = hydrogen_charge_exchange_same_isotope(
        Nh, Th, Vh, 1.0, Nhp, Thp, Vhp, 1.0, NORM,
    )
    atom_en, ion_en = hydrogen_charge_exchange_same_isotope_energy(
        Nh, Th, Vh, 1.0, Nhp, Thp, Vhp, 1.0, NORM, rate_multiplier=1.7,
    )
    atom_en0, ion_en0 = hydrogen_charge_exchange_same_isotope_energy(
        Nh, Th, Vh, 1.0, Nhp, Thp, Vhp, 1.0, NORM,
    )

    np.testing.assert_allclose(
        working_scaled["h"]["momentum_source"] - working_default["h"]["momentum_source"],
        atom_mom - atom_mom0, rtol=1e-12,
    )
    np.testing.assert_allclose(
        working_scaled["h+"]["momentum_source"] - working_default["h+"]["momentum_source"],
        ion_mom - ion_mom0, rtol=1e-12,
    )
    np.testing.assert_allclose(
        working_scaled["h"]["energy_source"] - working_default["h"]["energy_source"],
        atom_en - atom_en0, rtol=1e-12,
    )
    np.testing.assert_allclose(
        working_scaled["h+"]["energy_source"] - working_default["h+"]["energy_source"],
        ion_en - ion_en0, rtol=1e-12,
    )


def test_charge_exchange_cross_isotope_multiplier_wiring():
    Nh, Th, Vh = _rand(1, 3), _rand(1, 3), _rand(-1, 1)
    Vd = _rand(-1, 1)
    Ndp, Tdp, Vdp = _rand(1, 3), _rand(1, 3), _rand(-1, 1)
    Vhp = _rand(-1, 1)
    species = (
        SpeciesConfig(name="h", charge=0.0, AA=1.0, **_base_species(), charge_exchange_rate_multiplier=1.4),
        SpeciesConfig(name="h+", charge=1.0, AA=1.0, **_base_species()),
        SpeciesConfig(name="d", charge=0.0, AA=2.0, **_base_species()),
        SpeciesConfig(name="d+", charge=1.0, AA=2.0, **_base_species()),
    )
    config_scaled = _config(species, include_charge_exchange_cross_isotope=True,
                             charge_exchange_no_neutral_cx_mom_gain=True)
    config_default = _config(
        tuple(SpeciesConfig(**{**sp.__dict__, "charge_exchange_rate_multiplier": 1.0}) for sp in species),
        include_charge_exchange_cross_isotope=True, charge_exchange_no_neutral_cx_mom_gain=False,
    )

    def build_working():
        return {
            "h": _working(Nh, Th, Vh), "d": _working(Nh * 0.6, Th, Vd),
            "h+": _working(Ndp * 0.8, Tdp, Vhp), "d+": _working(Ndp, Tdp, Vdp),
        }

    working_scaled, working_default = build_working(), build_working()
    _apply_charge_exchange_cross_isotope(working_scaled, config_scaled)
    _apply_charge_exchange_cross_isotope(working_default, config_default)

    result = hydrogen_charge_exchange_cross_isotope(
        Nh, Th, Vh, 1.0, Ndp, Tdp, Vdp, 2.0, Vd, Vhp, NORM,
        rate_multiplier=1.4, no_neutral_cx_mom_gain=True,
    )
    result0 = hydrogen_charge_exchange_cross_isotope(Nh, Th, Vh, 1.0, Ndp, Tdp, Vdp, 2.0, Vd, Vhp, NORM)

    ds1, ms1, es1 = result["atom1"]
    ds1_0, ms1_0, es1_0 = result0["atom1"]
    np.testing.assert_allclose(
        working_scaled["h"]["density_source"] - working_default["h"]["density_source"],
        ds1 - ds1_0, rtol=1e-12,
    )
    np.testing.assert_allclose(
        working_scaled["h"]["momentum_source"] - working_default["h"]["momentum_source"],
        ms1 - ms1_0, rtol=1e-12,
    )


def test_collisions_momentum_energy_factor_wiring():
    Te, Ne = _rand(5, 10), _rand(1, 3)
    Ti, Ni = _rand(5, 10), _rand(1, 3)
    Ve, Vi = _rand(-1, 1), _rand(-1, 1)
    species = (
        SpeciesConfig(name="e", charge=-1.0, AA=1.0 / 1836.0, is_electron=True, **_base_species()),
        SpeciesConfig(name="h+", charge=1.0, AA=1.0, **_base_species()),
    )
    config_scaled = _config(species, include_collisions=True,
                             collisions_momentum_factor=2.0, collisions_energy_factor=0.5)
    config_default = _config(species, include_collisions=True)

    working_scaled = {"e": _working(Ne, Te, Ve), "h+": _working(Ni, Ti, Vi)}
    working_default = {"e": _working(Ne, Te, Ve), "h+": _working(Ni, Ti, Vi)}

    _apply_collisions(working_scaled, config_scaled)
    _apply_collisions(working_default, config_default)

    # Isolate the e-i cross term's momentum/energy exchange the same way
    # _apply_collisions computes it, at both factor settings, and confirm
    # the observed working-dict delta matches exactly.
    from bsting_lite.physics.collisions import electron_ion_collision_frequency, electron_ion_momentum_coefficient

    nu_ei = electron_ion_collision_frequency(Te, Ne, Ti, Ni, 1.0, 1.0, NORM)
    mom_coeff = electron_ion_momentum_coefficient(1.0)
    _, mom_e, mom_i, en_e, en_i = collide(
        nu_ei, 1.0 / 1836.0, 1.0, Ne, Ni, momentum_coefficient=mom_coeff, V1=Ve, V2=Vi, T1=Te, T2=Ti,
        momentum_factor=2.0, energy_factor=0.5,
    )
    _, mom_e0, mom_i0, en_e0, en_i0 = collide(
        nu_ei, 1.0 / 1836.0, 1.0, Ne, Ni, momentum_coefficient=mom_coeff, V1=Ve, V2=Vi, T1=Te, T2=Ti,
    )

    np.testing.assert_allclose(
        working_scaled["e"]["momentum_source"] - working_default["e"]["momentum_source"],
        mom_e - mom_e0, rtol=1e-12,
    )
    np.testing.assert_allclose(
        working_scaled["h+"]["energy_source"] - working_default["h+"]["energy_source"],
        en_i - en_i0, rtol=1e-12,
    )
