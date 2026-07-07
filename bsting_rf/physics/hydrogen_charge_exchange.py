"""Hydrogen charge exchange, ported from hermes-3's
hydrogen_charge_exchange.cxx -- same-isotope case only
(``atom1 + ion1 -> ion2 + atom2`` with ``atom1 == atom2`` and
``ion1 == ion2``, e.g. ``h + h+ -> h+ + h``); the cross-isotope case
(``h + d+ -> h+ + d``, needing a second real ion/neutral species pair of a
different isotope) is not ported -- this project has no deuterium/tritium
species.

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

from bsting_rf.config.normalization import Normalization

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
