"""Inter-species collisions, ported from hermes-3's collisions.cxx.
Purely algebraic (Component::transform, not finally/ddt) -- no operators,
no y-derivatives.

Scope: electron-electron, electron-ion, ion-ion (all Coulomb, NRL Formulary
2019 p.34), plus electron-neutral/ion-neutral/neutral-neutral (hard-sphere,
NRL's simpler charged-neutral/neutral-neutral elastic-scattering formula) --
covers every species pair reachable once a neutral species exists (see
physics/neutral_mixed.py).

Two layers, matching collisions.cxx's own structure:

- Collision-frequency formulas: each takes *normalized* T/N (bsting_lite's
  own convention throughout) plus a ``Normalization`` to convert to the
  eV/m^-3 the underlying physics formulas need internally. The Coulomb
  formulas convert to SI internally and divide by ``Omega_ci`` at the end;
  the hard-sphere (*_neutral) formulas' inputs already cancel out to a
  dimensionless (i.e. already-normalized) frequency directly -- confirmed
  from source, `nu_12 = vrel_normalized * (density2_normalized * Nnorm) *
  a0 * rho_s0`, and `Nnorm * a0 * rho_s0` is dimensionless by construction
  (`rho_s0 = Cs0/Omega_ci`), so no separate ``/Omega_ci`` is applied for
  these three -- unlike every Coulomb formula in this module, they also
  apply no low-T/low-N floor at all (confirmed: collisions.cxx's own
  electron_neutral/ion_neutral/neutral_neutral branches have no
  ``floor()`` calls, unlike electron_electron/electron_ion/ion_ion).
- ``collide()``: the momentum/energy exchange between two *different*
  species, given an already-normalized collision frequency -- ported from
  collisions.cxx's ``collide()``, specifically its
  ``if (&species1 != &species2)`` branch (self-collisions only contribute a
  collision frequency, no momentum/energy exchange with themselves, so
  there is nothing else to port for that case -- callers just add the
  frequency to that species' own collision_frequency directly).
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_lite.config.normalization import Normalization

# SI constants (bout/constants.hxx, namespace SI) -- kept local rather than
# importing scipy.constants so the exact values match what hermes-3 itself
# uses bit-for-bit.
QE = 1.602176634e-19
ME = 9.10938356e-31
MP = 1.672621898e-27
_C = 299792458.0
_MU0 = 4.0e-7 * 3.141592653589793
E0 = 1.0 / (_C**2 * _MU0)


def electron_electron_collision_frequency(
    Te: jnp.ndarray, Ne: jnp.ndarray, normalization: Normalization
) -> jnp.ndarray:
    """nu_ee, normalized."""
    Te_eV = Te * normalization.Tnorm
    Ne_m3 = Ne * normalization.Nnorm

    Te_lim = jnp.maximum(Te_eV, 0.1)
    Ne_lim = jnp.maximum(Ne_m3, 1e10)
    logTe = jnp.log(Te_lim)
    coulomb_log = (
        30.4 - 0.5 * jnp.log(Ne_lim) + (5.0 / 4) * logTe
        - jnp.sqrt(1e-5 + (logTe - 2.0) ** 2 / 16.0)
    )
    v1sq = 2.0 * Te_lim * QE / ME
    nu = (
        QE**4 * jnp.maximum(Ne_m3, 0.0) * jnp.maximum(coulomb_log, 1.0) * 2.0
        / (3.0 * (jnp.pi * 2.0 * v1sq) ** 1.5 * (E0 * ME) ** 2)
    )
    return nu / normalization.Omega_ci


def electron_ion_momentum_coefficient(Zi: float) -> float:
    """Braginskii 1965 parallel-momentum-exchange coefficient table."""
    if Zi == 1:
        return 0.51
    if Zi == 2:
        return 0.44
    if Zi == 3:
        return 0.40
    return 0.38  # Zi=4 exactly; tends to 0.29 as Zi -> infinity


def electron_ion_collision_frequency(
    Te: jnp.ndarray,
    Ne: jnp.ndarray,
    Ti: jnp.ndarray,
    Ni: jnp.ndarray,
    Zi: float,
    Ai: float,
    normalization: Normalization,
    ei_multiplier: float = 1.0,
) -> jnp.ndarray:
    """nu_ei (frequency for the electron species due to ion species i),
    normalized."""
    Te_eV = Te * normalization.Tnorm
    Ne_m3 = Ne * normalization.Nnorm
    Ti_eV = Ti * normalization.Tnorm
    Ni_m3 = Ni * normalization.Nnorm

    me_mi = ME / (MP * Ai)
    small = (Te_eV < 0.1) | (Ni_m3 < 1e10) | (Ne_m3 < 1e10)
    low_te = Te_eV < Ti_eV * me_mi
    mid_te = Te_eV < jnp.exp(2.0) * Zi**2

    coulomb_log = jnp.where(
        small,
        10.0,
        jnp.where(
            low_te,
            23.0 - 0.5 * jnp.log(Ni_m3) + 1.5 * jnp.log(Ti_eV) - jnp.log(Zi**2 * Ai),
            jnp.where(
                mid_te,
                30.0 - 0.5 * jnp.log(Ne_m3) - jnp.log(Zi) + 1.5 * jnp.log(Te_eV),
                31.0 - 0.5 * jnp.log(Ne_m3) + jnp.log(Te_eV),
            ),
        ),
    )

    vesq = 2.0 * jnp.maximum(Te_eV, 0.1) * QE / ME
    visq = 2.0 * jnp.maximum(Ti_eV, 0.1) * QE / (MP * Ai)

    nu = (
        QE**4 * Zi**2 * jnp.maximum(Ni_m3, 0.0) * jnp.maximum(coulomb_log, 1.0) * (1.0 + me_mi)
        / (3.0 * (jnp.pi * (vesq + visq)) ** 1.5 * (E0 * ME) ** 2)
        * ei_multiplier
    )
    return nu / normalization.Omega_ci


def ion_ion_collision_frequency(
    T1: jnp.ndarray,
    N1: jnp.ndarray,
    A1: float,
    Z1: float,
    T2: jnp.ndarray,
    N2: jnp.ndarray,
    A2: float,
    Z2: float,
    normalization: Normalization,
) -> jnp.ndarray:
    """nu_12 (frequency for species 1 due to species 2), normalized. Also
    valid for self-collisions (species 1 == species 2)."""
    T1_eV = T1 * normalization.Tnorm
    N1_m3 = N1 * normalization.Nnorm
    T2_eV = T2 * normalization.Tnorm
    N2_m3 = N2 * normalization.Nnorm

    T1_lim = jnp.maximum(T1_eV, 0.1)
    T2_lim = jnp.maximum(T2_eV, 0.1)
    N1_lim = jnp.maximum(N1_m3, 1e10)
    N2_lim = jnp.maximum(N2_m3, 1e10)

    coulomb_log = 29.91 - jnp.log(
        (Z1 * Z2 * (A1 + A2)) / (A1 * T2_lim + A2 * T1_lim)
        * jnp.sqrt(N1_lim * Z1**2 / T1_lim + N2_lim * Z2**2 / T2_lim)
    )

    mass1 = A1 * MP
    mass2 = A2 * MP
    v1sq = 2.0 * T1_lim * QE / mass1
    v2sq = 2.0 * T2_lim * QE / mass2
    charge1 = Z1 * QE
    charge2 = Z2 * QE

    nu = (
        (charge1 * charge2) ** 2 * jnp.maximum(N2_m3, 0.0) * jnp.maximum(coulomb_log, 1.0)
        * (1.0 + mass1 / mass2)
        / (3.0 * (jnp.pi * (v1sq + v2sq)) ** 1.5 * (E0 * mass1) ** 2)
    )
    return nu / normalization.Omega_ci


def electron_neutral_collision_frequency(
    Te: jnp.ndarray, Nn: jnp.ndarray, normalization: Normalization
) -> jnp.ndarray:
    """nu_en (frequency for the electron species due to neutral species n),
    already normalized -- no ``/Omega_ci`` needed, see module docstring.
    Off by default in hermes-3 (``electron_neutral=false``)."""
    a0 = 5e-19  # Cross-section [m^2]
    vth_e = jnp.sqrt((MP / ME) * Te)
    return vth_e * normalization.Nnorm * Nn * a0 * normalization.rho_s0


def ion_neutral_collision_frequency(
    T1: jnp.ndarray, A1: float, T2: jnp.ndarray, A2: float, N2: jnp.ndarray,
    normalization: Normalization,
) -> jnp.ndarray:
    """nu_12 (frequency for a *charged* species 1 due to neutral species 2),
    already normalized. Off by default in hermes-3 (``ion_neutral=false``).
    Also valid electron-neutral-style physics if species 1 happened to be
    charged and light, but electron-neutral uses its own distinct thermal-
    speed formula above -- these are not interchangeable."""
    a0 = 5e-19  # Cross-section [m^2]
    vrel = jnp.sqrt(T1 / A1 + T2 / A2)
    return vrel * N2 * normalization.Nnorm * a0 * normalization.rho_s0


def neutral_neutral_collision_frequency(
    T1: jnp.ndarray, A1: float, T2: jnp.ndarray, A2: float, N2: jnp.ndarray,
    normalization: Normalization,
) -> jnp.ndarray:
    """nu_12 between two neutral species (also valid for neutral self-
    collisions, species 1 == species 2), already normalized. On by default
    in hermes-3 (``neutral_neutral=true``). Same ``vrel`` formula as
    ``ion_neutral_collision_frequency``, only the cross-section differs --
    kept as a separate function (not a shared default arg) to mirror
    collisions.cxx's own separate, independently-toggled branches."""
    a0 = jnp.pi * (2.8e-10) ** 2  # Cross-section [m^2], kinetic diameter ~2.8e-10 m
    vrel = jnp.sqrt(T1 / A1 + T2 / A2)
    return vrel * N2 * normalization.Nnorm * a0 * normalization.rho_s0


def collide(
    nu_12: jnp.ndarray,
    A1: float,
    A2: float,
    N1: jnp.ndarray,
    N2: jnp.ndarray,
    momentum_coefficient: float = 1.0,
    V1: jnp.ndarray | float | None = None,
    V2: jnp.ndarray | float | None = None,
    T1: jnp.ndarray | float | None = None,
    T2: jnp.ndarray | float | None = None,
    momentum_factor: float = 1.0,
    energy_factor: float = 1.0,
    frictional_heating: bool = True,
    density_floor: float = 1e-5,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Momentum/energy exchange between two *different* species (species1
    != species2), all quantities normalized. Returns
    ``(nu2_contribution, momentum_source1, momentum_source2,
    energy_source1, energy_source2)``. ``nu2_contribution`` is what to add
    to species2's own collision_frequency (species1's is just ``nu_12``
    itself, added directly by the caller); momentum exchange only computed
    if at least one of V1/V2 is given, energy exchange only if at least one
    of T1/T2 is given -- matching collisions.cxx's ``isSet`` guards.
    """
    nu2_contribution = nu_12 * (A1 / A2) * N1 / jnp.maximum(N2, density_floor)

    momentum_source1 = jnp.zeros_like(nu_12)
    momentum_source2 = jnp.zeros_like(nu_12)
    energy_source1 = jnp.zeros_like(nu_12)
    energy_source2 = jnp.zeros_like(nu_12)

    if V1 is not None or V2 is not None:
        V1_ = V1 if V1 is not None else 0.0
        V2_ = V2 if V2 is not None else 0.0
        F12 = momentum_factor * momentum_coefficient * nu_12 * A1 * N1 * (V2_ - V1_)
        momentum_source1 = F12
        momentum_source2 = -F12

        if frictional_heating:
            energy_source1 = energy_source1 + (A2 / (A1 + A2)) * (V2_ - V1_) * F12
            energy_source2 = energy_source2 + (A1 / (A1 + A2)) * (V2_ - V1_) * F12

    if T1 is not None or T2 is not None:
        T1_ = T1 if T1 is not None else 0.0
        T2_ = T2 if T2 is not None else 0.0
        Q12 = energy_factor * nu_12 * 3.0 * N1 * (A1 / (A1 + A2)) * (T2_ - T1_)
        energy_source1 = energy_source1 + Q12
        energy_source2 = energy_source2 - Q12

    return nu2_contribution, momentum_source1, momentum_source2, energy_source1, energy_source2
