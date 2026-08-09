"""Density continuity equation, ported from hermes-3's evolve_density.cxx --
Group-1 minimal scope: fixed/prescribed parallel velocity (no self-consistent
momentum equation yet), no ExB advection (needs vorticity/phi, not ported
yet), no low-density diffusion/hyper-diffusion (all off by default in the
C++ source too).

Confirmed from evolve_density.cxx::finally(): when a parallel velocity is
set and no ExB/phi terms are active, the whole RHS reduces to exactly:

    ddt(N) = -Div_par_mod(N, V, fastest_wave, flow_ylow, fixflux=false,
                          dissipative) + Sn

where Sn is the density source (species["density_source"]). This is a
direct, minimal transcription of that reduced case -- see
operators/finite_volume.py for Div_par_mod itself.
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_lite.fci.transform import FCITransform, ydown, yup
from bsting_lite.grid.geometry import Geometry
from bsting_lite.operators.finite_volume import FVGeometry, div_par_mod
from bsting_lite.operators.perpendicular import div_perp_lap_fv_index


def evolve_density(
    N: jnp.ndarray,
    V: jnp.ndarray,
    source: jnp.ndarray,
    transform: FCITransform,
    fv_geometry: FVGeometry,
    wave_speed: jnp.ndarray | None = None,
    dissipative: bool = False,
    geometry: Geometry | None = None,
    density_floor: float = 1e-5,
    low_n_diffuse_perp: bool = False,
    P: jnp.ndarray | None = None,
    pressure_floor: float = 1e-5,
    low_p_diffuse_perp: bool = False,
    N_up_bndry: jnp.ndarray | None = None,
    N_down_bndry: jnp.ndarray | None = None,
    V_up_bndry: jnp.ndarray | None = None,
    V_down_bndry: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """ddt(N) for a single species with a prescribed parallel velocity V.

    ``N_up_bndry``/``N_down_bndry``/``V_up_bndry``/``V_down_bndry`` (task
    #179, 2026-07-28): the same ``sheath_boundary_parallel`` override
    mechanism ``evolve_pressure.py``/``evolve_momentum.py`` already use --
    real hermes-3's ``evolve_density.cxx:270``,
    ``N.setBoundaryTo(get<Field3D>(species["density"]))``, re-syncs the
    density field's own boundary from the sheath-corrected value
    immediately before its own ``FV::Div_par_mod`` advection call --
    confirmed from source. `physics/rhs.py::_apply_sheath_boundary`
    already computes the matching override (``overrides[species]
    ["Nlim_up_bndry"]`` etc.), just never wired it here before.

    A first attempt at this fix (same day) was tested against real
    hermes-3 and found to make agreement WORSE, not better -- root-caused
    to a SEPARATE, previously-undiscovered gap in ``sheath_boundary_
    parallel.py`` itself: ``limit_free``/``extrapolate_grad_o2`` (feeding
    ``ion_boundary_values``'s own ``Ni_next``/``Vi_next``) always used
    their full O2/scaled forms, missing the ``valid()==0`` "double-outer"
    O1 fallback task #136 had already found and fixed for phi specifically
    but never extended to the ion-side boundary-value machinery. Fixing
    THAT (see ``sheath_boundary_parallel.py::limit_free``'s own docstring)
    took this function's own boundary residual from worse-than-uncorrected
    down to ~8x better than uncorrected on a real curved-grid reference
    (`tests/validation_runs/sheath_boundary_electron_zero_current_curved`)
    -- see PARITY.md's task #179 entry for the full investigation and
    remaining (much smaller, same-class-as-momentum's) residual.
    """
    if wave_speed is None:
        wave_speed = jnp.zeros_like(N)

    V_up, V_down = yup(V, transform), ydown(V, transform)
    N_up_natural, N_down_natural = yup(N, transform), ydown(N, transform)

    f_up_bndry = f_down_bndry = v_up_bndry = v_down_bndry = None
    if N_up_bndry is not None:
        f_up_bndry = jnp.where(transform.forward.is_boundary_outer, N_up_bndry, N_up_natural)
    if N_down_bndry is not None:
        f_down_bndry = jnp.where(transform.backward.is_boundary_outer, N_down_bndry, N_down_natural)
    if V_up_bndry is not None:
        v_up_bndry = jnp.where(transform.forward.is_boundary_outer, V_up_bndry, V_up)
    if V_down_bndry is not None:
        v_down_bndry = jnp.where(transform.backward.is_boundary_outer, V_down_bndry, V_down)

    advection, _flow_ylow = div_par_mod(
        N, V, wave_speed, transform, fv_geometry, dissipative=dissipative, bndry_flux=True,
        f_up_bndry=f_up_bndry, f_down_bndry=f_down_bndry,
        v_up_bndry=v_up_bndry, v_down_bndry=v_down_bndry,
    )
    ddt_N = -advection + source

    if low_n_diffuse_perp:
        # task #177: evolve_density.cxx:319-322 -- "Diffusion which kicks
        # in at very low density, in order to help prevent negative
        # density regions" (real hermes-3's own comment on the sibling
        # low_n_diffuse flag). See operators/perpendicular.py::
        # div_perp_lap_fv_index's own docstring for the operator itself
        # (ported bug-for-bug from div_ops.cxx::Div_Perp_Lap_FV_Index).
        coeff = density_floor / jnp.maximum(N, 1e-3 * density_floor)
        ddt_N = ddt_N + div_perp_lap_fv_index(coeff, N, geometry)

    if low_p_diffuse_perp:
        # task #177 follow-up: evolve_density.cxx:324-326 -- same operator,
        # sibling flag, but the coefficient is pressure-driven instead of
        # density-driven (`floor(P, 1e-3*pressure_floor)`, not N).
        Plim = jnp.maximum(P, 1e-3 * pressure_floor)
        ddt_N = ddt_N + div_perp_lap_fv_index(pressure_floor / Plim, N, geometry)

    return ddt_N
