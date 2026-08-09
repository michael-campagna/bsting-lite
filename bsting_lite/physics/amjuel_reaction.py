"""Shared AMJUEL reaction-rate machinery, ported from hermes-3's
amjuel_reaction.hxx -- the core numerical piece (a double log-polynomial
fit in temperature/density) underlying both amjuel_hyd_ionisation.cxx and
amjuel_hyd_recombination.cxx.

Two independently-testable pieces, matching the C++ split:

- ``amjuel_rate``: the raw double polynomial fit evaluation
  (``AmjuelReaction::evaluate``, amjuel.pdf page 20) -- pure numerics, no
  species/physics involved at all. Given a 9x9 coefficient table and
  (T [eV], n [m^-3]), returns a rate coefficient in m^3/s.
- ``electron_reaction``: the momentum/energy/particle bookkeeping for a
  generic electron-driven reaction ``e + from -> to [+ e...]``
  (``AmjuelReaction::electron_reaction``) -- shared by ionisation
  (from=neutral, to=ion) and recombination (from=ion, to=neutral, called
  with electron_heating=13.6 eV). Returns the four channels hermes-3 itself
  exposes as independent diagnostics (``S<ion>_iz``/``F<ion>_iz``/
  ``E<ion>_iz``/``R<ion>_ex`` and their ``_rec`` counterparts) so this can
  be validated against real hermes-3 output one channel at a time, before
  ever combining them into a full density/momentum/energy_source update.
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_lite.config.normalization import Normalization


def amjuel_rate(coefs: tuple[tuple[float, ...], ...], T_eV: jnp.ndarray, n_m3: jnp.ndarray) -> jnp.ndarray:
    """Double polynomial fit in log(T), log(n/1e14 cm^-3) -- ``coefs[i][j]``
    multiplies ``log(T)^i * log(n/1e14)^j``. Returns a rate in m^3/s (the
    fit itself is in cm^3/s, per AMJUEL convention -- ``* 1e-6`` converts).
    Clips inputs to the fit's own range of validity (0.1-1e4 eV,
    1e14-1e22 m^-3), matching ``AmjuelReaction::clip``.
    """
    T = jnp.clip(T_eV, 0.1, 1e4)
    n = jnp.clip(n_m3, 1e14, 1e22)
    log_ntilde = jnp.log(n / 1e14)
    log_T = jnp.log(T)

    result = jnp.zeros_like(T + n)
    logT_i = jnp.ones_like(result)
    for row in coefs:
        logn_j = jnp.ones_like(result)
        for c in row:
            result = result + c * logn_j * logT_i
            logn_j = logn_j * log_ntilde
        logT_i = logT_i * log_T
    return jnp.exp(result) * 1e-6


def electron_reaction(
    Ne: jnp.ndarray,
    Te: jnp.ndarray,
    N1: jnp.ndarray,
    T1: jnp.ndarray,
    V1: jnp.ndarray,
    AA: float,
    rate_coefs: tuple[tuple[float, ...], ...],
    radiation_coefs: tuple[tuple[float, ...], ...],
    electron_heating: float,
    normalization: Normalization,
    rate_multiplier: float = 1.0,
    radiation_multiplier: float = 1.0,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """The four reaction channels for ``e + from_ion -> to_ion [+ e...]``,
    all normalized -- matching hermes-3's own diagnostic outputs exactly:

    - ``reaction_rate`` (``S<to>_iz``/``S<to>_rec``): particles/time,
      subtracted from ``from_ion["density_source"]``, added to
      ``to_ion["density_source"]``.
    - ``momentum_exchange`` (``F<to>_iz``/``F<to>_rec``): subtracted from
      ``from_ion["momentum_source"]``, added to ``to_ion["momentum_source"]``.
    - ``energy_exchange`` (``E<to>_iz``/``E<to>_rec``): thermal energy,
      subtracted from ``from_ion["energy_source"]``, added to
      ``to_ion["energy_source"]``.
    - ``energy_loss`` (``-R<to>_ex``/``-R<to>_rec``): subtracted from
      ``electron["energy_source"]``.

    Not included here (caller's responsibility, since they depend on
    quantities beyond this function's own four return values): the
    kinetic-to-thermal ``to_ion["energy_source"] += 0.5*AA*reaction_rate*
    (V1-V2)^2`` term (needs ``to_ion``'s own velocity ``V2``), and --
    since hydrogen ionisation/recombination always have ``from_charge !=
    to_charge`` (neutral vs. ion) -- the electron quasineutrality
    correction: ``electron["density_source"] += (to_charge - from_charge)
    * reaction_rate``, plus (electrons always have a velocity in this
    project) ``electron["energy_source"] += 0.5*Ae*(to_charge-from_charge)
    * reaction_rate * Ve^2``. Neither correction shows up in the four
    returned channels above (they're not part of hermes-3's own
    ``S``/``F``/``E``/``R`` diagnostics either -- confirmed by validating
    against those diagnostics directly), but both are real parts of the
    actual ``ddt(Ne)``/``ddt(Pe)`` and must be added when assembling a
    full RHS (see ``physics/rhs.py::_apply_atomic_reactions``).
    """
    Tnorm, Nnorm, FreqNorm = normalization.Tnorm, normalization.Nnorm, normalization.Omega_ci

    reaction_rate = (
        Ne * N1 * amjuel_rate(rate_coefs, Te * Tnorm, Ne * Nnorm) * Nnorm / FreqNorm * rate_multiplier
    )
    momentum_exchange = reaction_rate * AA * V1
    energy_exchange = reaction_rate * (3.0 / 2.0) * T1
    energy_loss = (
        Ne * N1 * amjuel_rate(radiation_coefs, Te * Tnorm, Ne * Nnorm) * Nnorm / (Tnorm * FreqNorm)
        * radiation_multiplier
    )
    energy_loss = energy_loss - (electron_heating / Tnorm) * reaction_rate * radiation_multiplier

    return reaction_rate, momentum_exchange, energy_exchange, energy_loss
