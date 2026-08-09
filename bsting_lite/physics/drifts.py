"""Diamagnetic and ExB drift, ported from hermes-3's ``diamagnetic_drift_fci.
cxx`` and the ExB terms built directly into ``evolve_density.cxx``/
``evolve_momentum.cxx``/``evolve_pressure.cxx`` (there is no separate
``exb_drift`` component -- ExB advection activates automatically inside
each evolve_* whenever ``state["fields"]["phi"]`` is set and the species is
charged).

Diamagnetic drift is purely algebraic given each species' own N/T/P/NV and
charge plus static geometry -- no Phi, no new evolved field. Confirmed from
source: for every species with both ``charge`` and ``temperature`` set
(skipping any species with |charge| < 1e-5, i.e. neutrals), this adds an
Arakawa-bracket ("diamagnetic current") correction to density_source/
momentum_source/energy_source -- the same accumulator pattern
``anomalous_diffusion_3d``/``collisions`` already feed into evolve_density/
momentum/pressure. The FCI variant's ``bracket_factor`` uses the *un-sliced*
(no yup/ydown) metric fields directly (``coord->g_22.
withoutParallelSlices()``), so this needs only the plain per-point
geometry -- no FCI transform/yup/ydown at all.

ExB drift needs a prescribed ``phi`` (electrostatic potential) -- normally
supplied by the vorticity/Laplacian solve, deliberately not ported yet (see
the project plan's build order: drifts come before vorticity). This module
takes ``phi`` as an external input instead, exactly like ``thermal_
conduction``'s ``kappa_par`` before ``collisions`` supplied it self-
consistently -- validated against a real hermes-3 run with ``phi`` read
directly from its dump.

Confirmed from source (``div_ops.cxx::Div_n_bxGrad_f_B_XPPM``): for FCI
grids specifically, this operator collapses to exactly
``-bracket(n, phi, BRACKET_ARAKAWA)`` -- the elaborate XPPM stencil in the
same function is a non-FCI-only code path, never reached here. So ExB
advection for N/NV/P is structurally identical to diamagnetic drift's own
bracket usage, just with ``phi`` (not ``T*X/charge``) as the second bracket
argument, and no per-species charge division:

    ddt(X)_ExB = scale_ExB * bracket(X, phi, ARAKAWA) * bracket_factor   (X in N, NV, P)

evolve_momentum.cxx additionally has a genuinely new term -- the parallel
electric field force ``-charge * N * Grad_par(phi)`` -- not expressible as
an Arakawa bracket, needing ``phi``'s own FCI yup/ydown slices. (The
``Apar``/``Apar_flutter`` electromagnetic branches alongside it are out of
scope -- this is a purely electrostatic port.)
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_lite.fci.transform import FCITransform, ydown, yup
from bsting_lite.grid.geometry import Geometry
from bsting_lite.operators.parallel import grad_par
from bsting_lite.operators.perpendicular import arakawa_bracket


def diamagnetic_drift_sources(
    N: jnp.ndarray,
    T: jnp.ndarray,
    P: jnp.ndarray,
    NV: jnp.ndarray,
    charge: float,
    geometry: Geometry,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Returns (density_source, momentum_source, energy_source) corrections
    to *add* to the existing accumulators (already sign-flipped to match
    the C++'s ``subtract(source, jdia_bracket)``). Caller is responsible for
    skipping species with |charge| < 1e-5 (e.g. neutrals), matching
    ``DiamagneticDriftFCI::transform``'s own guard.
    """
    bracket_factor = jnp.sqrt(geometry.g_22) / (geometry.J * geometry.Bxy)
    logB = jnp.log(geometry.Bxy)

    def jdia(field: jnp.ndarray) -> jnp.ndarray:
        return 2.0 * arakawa_bracket(logB, T * field / charge, geometry.dx, geometry.dz) * bracket_factor

    density_source = -jdia(N)
    momentum_source = -jdia(NV)
    energy_source = -(5.0 / 2.0) * jdia(P)
    return density_source, momentum_source, energy_source


def exb_advection_term(
    X: jnp.ndarray, phi: jnp.ndarray, geometry: Geometry, scale_ExB: float = 1.0,
) -> jnp.ndarray:
    """``scale_ExB * bracket(X, phi, ARAKAWA) * bracket_factor`` -- the ExB
    advection contribution to ddt(X) for X in {N, NV, P} (see module
    docstring for the ``Div_n_bxGrad_f_B_XPPM`` FCI-collapse derivation).
    Fits directly into the same additive density_source/momentum_source/
    "plain" pressure-rate ``source`` accumulators every other rhs.py cross-
    term uses -- no ``energy_source``-style 2/3 conversion, since the C++
    applies this term to P directly, undivided.
    """
    bracket_factor = jnp.sqrt(geometry.g_22) / (geometry.J * geometry.Bxy)
    return scale_ExB * arakawa_bracket(X, phi, geometry.dx, geometry.dz) * bracket_factor


def exb_parallel_force(
    charge: float,
    N: jnp.ndarray,
    phi: jnp.ndarray,
    transform: FCITransform,
    geometry: Geometry,
    phi_up: jnp.ndarray | None = None,
    phi_down: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """``-charge * N * Grad_par(phi)`` -- evolve_momentum.cxx's parallel
    electric field force, additive into the same momentum_source
    accumulator as ``exb_advection_term``.

    ``phi_up``/``phi_down`` (optional): pass these to override phi's own
    plain FCI same-direction interpolation at sheath-boundary points (task
    #135) -- real hermes-3 writes ``sheath_boundary_parallel.cxx``'s own
    boundary-corrected phi back into ``state["fields"]["phi"]``, and since
    ``EvolveMomentum::finally()`` (where this term lives) always runs
    strictly after every component's ``transform()`` (including sheath_
    boundary_parallel's), it always sees the corrected value there, not
    the raw invalid (field-line-left-domain) FCI interpolation. See
    ``physics/sheath_boundary_parallel.py::free_boundary_phi_guard`` and
    ``physics/rhs.py``'s own module docstring for the caller-side wiring.
    Defaults to the plain ``yup``/``ydown`` when not given (e.g. no
    sheath_boundary_parallel component, or a prescribed non-vorticity
    phi)."""
    if phi_up is None:
        phi_up = yup(phi, transform)
    if phi_down is None:
        phi_down = ydown(phi, transform)
    return -charge * N * grad_par(phi_up, phi_down, geometry.dy, geometry.g_22)
