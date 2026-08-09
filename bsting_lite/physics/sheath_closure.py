"""JAX port of hermes-3's ``sheath_closure.cxx``: a small, purely
algebraic sheath-current-closure component, used by ``examples/fci/
blob2d-te-ti`` instead of ``sheath_boundary_parallel`` (real hermes-3
restricts it to ``ny=1`` 2D domains with no real parallel boundary to
apply a sheath BC to -- see ``sheath_closure.hxx``'s own docstring --
but nothing in this module's algebra assumes ``ny=1``, so bsting_lite
doesn't enforce it either).

Computes the divergence of the sheath current directly from the
electron density and electrostatic potential (``DivJsh = n_e * (phi -
offset) / L_par``) rather than a parallel closure/connection: this feeds
vorticity's own optional ``fields["DivJextra"]`` term (see
``physics/rhs.py::_compute_ddt_vorticity``) and the electron
``density_source``/``energy_source``. The optional ``sinks=true`` branch
adds a mixture-sound-speed density/energy sink to every species,
allowing a purely source-driven 2D turbulence simulation (no real
domain boundary at all) to reach a sheath-limited steady state.
"""

from __future__ import annotations

import jax.numpy as jnp


def sheath_closure_divj(n_e: jnp.ndarray, phi: jnp.ndarray, offset: float, L_par: float) -> jnp.ndarray:
    """``DivJsh`` -- sheath_closure.cxx's divergence of the sheath current.
    Added to ``fields["DivJextra"]`` (picked up by vorticity's own
    ``ddt(Vort) += DivJextra``) and to the electron ``density_source``."""
    return n_e * (phi - offset) / L_par


def sheath_closure_heat_flux(n_e: jnp.ndarray, T_e: jnp.ndarray, sheath_gamma: float, L_par: float) -> jnp.ndarray:
    """Sheath-limited electron heat transmission (Stangeby's gamma),
    subtracted from the electron ``energy_source`` when the electron
    species has a ``temperature`` set -- sheath_closure.cxx's own
    ``qsheath = floor(sheath_gamma * n * Te * sqrt(Te), 0.0)`` (BOUT-dev's
    ``floor(f, 0.0)`` clips a field to a minimum of ``0.0``, i.e.
    ``jnp.maximum``), divided by ``L_par``."""
    qsheath = jnp.maximum(sheath_gamma * n_e * T_e * jnp.sqrt(T_e), 0.0)
    return qsheath / L_par


def mixture_sound_speed(species_N_T_AA: list[tuple[jnp.ndarray, jnp.ndarray, float]]) -> jnp.ndarray:
    """``c_s = sqrt(P_total / rho_total)`` -- sheath_closure.cxx's own
    total-pressure/total-mass-density mixture sound speed, used only by
    the ``sinks=true`` branch below."""
    P_total = sum(N * T for N, T, _AA in species_N_T_AA)
    rho_total = sum(AA * N for N, _T, AA in species_N_T_AA)
    return jnp.sqrt(P_total / rho_total)


def sheath_closure_sink_flux(N: jnp.ndarray, c_s: jnp.ndarray, L_par: float) -> jnp.ndarray:
    """``floor(N * c_s, 0.0) / L_par`` -- the density sink flux applied to
    every species (and, scaled by ``sheath_gamma_ions`` and ``T``, the
    non-electron energy sink) when ``sinks=true``."""
    return jnp.maximum(N * c_s, 0.0) / L_par
