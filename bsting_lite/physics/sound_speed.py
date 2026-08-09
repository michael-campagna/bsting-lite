"""System sound speed, ported from hermes-3's sound_speed.cxx. Genuinely
multi-species (iterates over every species' pressure/density/temperature),
so this is the first component in bsting_lite written directly against a
plain Python list of per-species dicts rather than a single species' worth
of arrays -- the pattern ``physics/rhs.py``'s real species loop follows.

    sound_speed  = sqrt(sum(P_s) / sum(N_s * AA_s))          -- collective
    fastest_wave = max(sound_speed, max_s(sqrt(T_s / AA_s)), [alfven_speed])

Confirmed from source: ``electron_dynamics=False`` excludes the electron
species from the *per-species* sqrt(T/AA) max (but its pressure still
counts toward the collective ``total_pressure``) -- matches the ``continue``
placed *after* the ``total_pressure +=`` line in the C++.
"""

from __future__ import annotations

from typing import TypedDict

import jax.numpy as jnp


class SpeciesSoundSpeedInputs(TypedDict, total=False):
    density: jnp.ndarray
    pressure: jnp.ndarray
    temperature: jnp.ndarray
    AA: float
    is_electron: bool


def sound_speed(
    species: list[SpeciesSoundSpeedInputs],
    electron_dynamics: bool = True,
    temperature_floor: float = 0.0,
    fastest_wave_factor: float = 1.0,
    density_floor: float = 1e-10,
    alfven_wave: bool = False,
    beta_norm: float = 0.0,
    Bxy: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Returns (sound_speed, fastest_wave). ``beta_norm``/``Bxy`` are only
    used if ``alfven_wave`` -- ``beta_norm = Bnorm / sqrt(mu0*Nnorm*Mp) /
    Cs0`` (computed by the caller; not validated against a real hermes-3
    run since no reference example enables it)."""
    total_pressure = 0.0
    total_density = 0.0
    fastest_wave = 0.0

    for sp in species:
        if "pressure" in sp:
            total_pressure = total_pressure + sp["pressure"]

        if sp.get("is_electron", False) and not electron_dynamics:
            continue

        if "AA" in sp:
            AA = sp["AA"]
            if "density" in sp:
                total_density = total_density + sp["density"] * AA
            if "temperature" in sp:
                cs = jnp.sqrt(jnp.maximum(sp["temperature"], temperature_floor) / AA)
                fastest_wave = jnp.maximum(fastest_wave, cs)

    total_density = jnp.maximum(total_density, density_floor)
    collective_sound_speed = jnp.sqrt(total_pressure / total_density)
    fastest_wave = jnp.maximum(fastest_wave, collective_sound_speed)

    if alfven_wave:
        alfven_speed = beta_norm * Bxy / jnp.sqrt(total_density)
        fastest_wave = jnp.maximum(fastest_wave, alfven_speed)

    return collective_sound_speed, fastest_wave * fastest_wave_factor
