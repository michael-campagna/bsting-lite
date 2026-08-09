"""Hydrogen charge exchange, ported from hermes-3's
hydrogen_charge_exchange.cxx. Two cases, both sharing the same underlying
``calculate_rates`` formula (Amjuel reaction 3.1.8) but different
particle-transfer bookkeeping:

- ``hydrogen_charge_exchange_same_isotope``/``..._energy``: ``atom1 ==
  atom2`` and ``ion1 == ion2`` (e.g. ``h + h+ -> h+ + h``) -- no net
  particle transfer between species (skipped in the real C++ via its own
  ``if ((&atom1 != &atom2) or (&ion1 != &ion2))`` guard), only momentum/
  energy exchange.
- ``hydrogen_charge_exchange_cross_isotope`` (added 2026-07-13, task
  #120): the general ``atom1 + ion1 -> ion2 + atom2`` case with four
  *distinct* species (e.g. ``h + d+ -> h+ + d`` -- ``register_cx_hd`` in
  ``hydrogen_charge_exchange.hxx``), which DOES transfer particle density
  between the two isotopes' N (atom1 -> ion2, ion1 -> atom2), in addition
  to the momentum/energy exchange the same-isotope case already has.
  Requires a second real ion/neutral species pair of a different isotope
  (AA) -- see ``tests/validation_runs/hydrogen_charge_exchange_cross_
  isotope_curved`` for the validation setup (a synthetic "d"/"d+" AA=2.0
  pair on the same real curved grid, since this project has no genuine
  deuterium physics elsewhere).

    p + H(1s) -> H(1s) + p   (Amjuel reaction 3.1.8, page 43)

Rate depends on an *effective* temperature combining both colliding
species (``Teff = Tatom/Aatom + Tion/Aion``, in eV) via its own fit (not
the shared ``amjuel_reaction.py`` double-polynomial machinery -- a
different, single-variable log-polynomial specific to this reaction).

Returns the primitive channels hermes-3 itself exposes as diagnostics
(``F<atom><ion>+_cx = ion_mom - atom_mom``, ``E<atom><ion>+_cx = ion_energy
- atom_energy``, ``K<atom><ion>+_cx = atom_rate``) plus the pieces needed
to assemble the full momentum/energy_source update (including the
frictional-heating term, which the same-isotope diagnostics don't expose
separately -- see ``calculate_rates``'s own C++ comments).
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_lite.config.normalization import Normalization

# Amjuel reaction 3.1.8 (page 43): ln(sigmav) = b0 + sum_{i=1}^{8} b_i * ln(Teff)^i
_B0 = -18.5028
_B = (
    0.3708409, 7.949876e-3, -6.143769e-4, -4.698969e-4,
    -4.096807e-4, 1.440382e-4, -1.514243e-5, 5.122435e-7,
)


def hydrogen_cx_rate_coefficient(
    T_atom: jnp.ndarray, AA_atom: float, T_ion: jnp.ndarray, AA_ion: float, normalization: Normalization,
    rate_multiplier: float = 1.0,
) -> jnp.ndarray:
    """sigmav, normalized -- the reaction's own effective-temperature fit,
    clipped to [0.01, 1e4] eV per ``HydrogenChargeExchange::calculate_rates``."""
    Teff_eV = (T_atom / AA_atom + T_ion / AA_ion) * normalization.Tnorm
    Teff_eV = jnp.clip(Teff_eV, 0.01, 1e4)
    lnT = jnp.log(Teff_eV)

    ln_sigmav = jnp.full_like(Teff_eV, _B0)
    lnT_i = lnT
    for b in _B:
        ln_sigmav = ln_sigmav + b * lnT_i
        lnT_i = lnT_i * lnT

    return jnp.exp(ln_sigmav) * (1e-6 * normalization.Nnorm / normalization.Omega_ci) * rate_multiplier


def hydrogen_charge_exchange_same_isotope(
    N_atom: jnp.ndarray,
    T_atom: jnp.ndarray,
    V_atom: jnp.ndarray,
    AA_atom: float,
    N_ion: jnp.ndarray,
    T_ion: jnp.ndarray,
    V_ion: jnp.ndarray,
    AA_ion: float,
    normalization: Normalization,
    rate_multiplier: float = 1.0,
    no_neutral_cx_mom_gain: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Same-isotope charge exchange (``h + h+ -> h+ + h``): no net particle
    transfer (atom1==atom2, ion1==ion2 in hermes-3's own terms), so no
    density_source contribution. Returns
    ``(atom_momentum_source, ion_momentum_source, atom_rate, ion_rate)`` --
    the full combined momentum_source deltas for each species (matching
    hermes-3's own combination of the atom1/atom2 and ion1/ion2 aliased-
    object updates), and ``atom_rate``/``ion_rate`` (``= K<atom><ion>+_cx``/
    its unexposed mirror, ``N_ion * sigmav``/``N_atom * sigmav``) for
    collision_frequency accumulation. Energy sources are returned
    separately by ``hydrogen_charge_exchange_same_isotope_energy`` since
    they need both species' velocities already computed here.
    """
    sigmav = hydrogen_cx_rate_coefficient(T_atom, AA_atom, T_ion, AA_ion, normalization, rate_multiplier)
    R = N_atom * N_ion * sigmav

    atom_mom = R * AA_atom * V_atom
    ion_mom = R * AA_ion * V_ion

    atom_momentum_source = ion_mom - atom_mom
    ion_gain = atom_mom if not no_neutral_cx_mom_gain else jnp.zeros_like(atom_mom)
    ion_momentum_source = ion_gain - ion_mom

    atom_rate = N_ion * sigmav
    ion_rate = N_atom * sigmav
    return atom_momentum_source, ion_momentum_source, atom_rate, ion_rate


def hydrogen_charge_exchange_same_isotope_energy(
    N_atom: jnp.ndarray,
    T_atom: jnp.ndarray,
    V_atom: jnp.ndarray,
    AA_atom: float,
    N_ion: jnp.ndarray,
    T_ion: jnp.ndarray,
    V_ion: jnp.ndarray,
    AA_ion: float,
    normalization: Normalization,
    rate_multiplier: float = 1.0,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Returns ``(atom_energy_source, ion_energy_source)`` for same-isotope
    charge exchange: thermal-energy transfer (``ion_energy - atom_energy``,
    the ``E<atom><ion>+_cx`` diagnostic, and its negative) plus each
    species' own frictional-heating term (``0.5*AA*R*(V_ion-V_atom)^2``,
    not separately diagnosed by hermes-3 in the same-isotope case, but
    still a real part of the real ``energy_source`` -- see module
    docstring)."""
    sigmav = hydrogen_cx_rate_coefficient(T_atom, AA_atom, T_ion, AA_ion, normalization, rate_multiplier)
    R = N_atom * N_ion * sigmav

    atom_energy = (3.0 / 2.0) * R * T_atom
    ion_energy = (3.0 / 2.0) * R * T_ion
    dv_sq = (V_ion - V_atom) ** 2

    atom_energy_source = ion_energy - atom_energy + 0.5 * AA_ion * R * dv_sq
    ion_energy_source = atom_energy - ion_energy + 0.5 * AA_atom * R * dv_sq
    return atom_energy_source, ion_energy_source


def hydrogen_charge_exchange_cross_isotope(
    N_atom1: jnp.ndarray,
    T_atom1: jnp.ndarray,
    V_atom1: jnp.ndarray,
    AA_atom1: float,
    N_ion1: jnp.ndarray,
    T_ion1: jnp.ndarray,
    V_ion1: jnp.ndarray,
    AA_ion1: float,
    V_atom2: jnp.ndarray,
    V_ion2: jnp.ndarray,
    normalization: Normalization,
    rate_multiplier: float = 1.0,
    no_neutral_cx_mom_gain: bool = False,
) -> dict[str, tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
    """General cross-isotope charge exchange, ``atom1 + ion1 -> ion2 +
    atom2`` with all four species distinct (e.g. ``h + d+ -> h+ + d``:
    atom1="h", ion1="d+", atom2="d", ion2="h+" -- matches
    ``HydrogenChargeExchangeIsotope<Isotope1,Isotope2>::transform``'s own
    ``calculate_rates(state[Isotope1], state[Isotope2+'+'],
    state[Isotope2], state[Isotope1+'+'], ...)`` call exactly).

    Unlike the same-isotope case, this DOES transfer particle density
    (atom1 -> ion2, ion1 -> atom2) since the two isotopes are tracked as
    genuinely separate species -- the real C++'s ``if ((&atom1 != &atom2)
    or (&ion1 != &ion2))`` guard is unconditionally true here. Only
    atom2/ion2's *velocity* is needed (for the frictional-heating term)
    -- their density/temperature don't enter this reaction's own rate or
    sources.

    Returns a dict with one ``(density_source, momentum_source,
    energy_source)`` tuple per role ("atom1", "ion1", "atom2", "ion2");
    the caller (physics/rhs.py) adds each into the corresponding real
    species' accumulators, plus ``atom1``'s ``collision_frequency +=
    atom_rate`` and ``ion1``'s ``collision_frequency += ion_rate``
    (returned separately under the "atom_rate"/"ion_rate" keys, matching
    the same-isotope function's own convention) -- see
    ``add(atom1["collision_frequency"], atom_rate); add(ion1[...],
    ion_rate);`` in the real ``calculate_rates``.
    """
    sigmav = hydrogen_cx_rate_coefficient(T_atom1, AA_atom1, T_ion1, AA_ion1, normalization, rate_multiplier)
    R = N_atom1 * N_ion1 * sigmav

    atom_mom = R * AA_atom1 * V_atom1
    ion_mom = R * AA_ion1 * V_ion1
    atom_energy = 1.5 * R * T_atom1
    ion_energy = 1.5 * R * T_ion1

    ion2_gain_mom = atom_mom if not no_neutral_cx_mom_gain else jnp.zeros_like(atom_mom)

    atom1_ds = -R
    ion1_ds = -R
    atom2_ds = R
    ion2_ds = R

    atom1_ms = -atom_mom
    ion1_ms = -ion_mom
    atom2_ms = ion_mom
    ion2_ms = ion2_gain_mom

    atom1_es = -atom_energy
    ion1_es = -ion_energy
    atom2_es = ion_energy + 0.5 * AA_ion1 * R * (V_atom2 - V_ion1) ** 2
    ion2_es = atom_energy + 0.5 * AA_atom1 * R * (V_ion2 - V_atom1) ** 2

    atom_rate = N_ion1 * sigmav
    ion_rate = N_atom1 * sigmav

    return {
        "atom1": (atom1_ds, atom1_ms, atom1_es),
        "ion1": (ion1_ds, ion1_ms, ion1_es),
        "atom2": (atom2_ds, atom2_ms, atom2_es),
        "ion2": (ion2_ds, ion2_ms, ion2_es),
        "atom_rate": atom_rate,
        "ion_rate": ion_rate,
    }
