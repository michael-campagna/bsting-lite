"""Parallel momentum equation, ported from hermes-3's evolve_momentum.cxx --
group-2 scope: no ExB/phi terms (needs vorticity, not ported yet), no
electromagnetic (Apar) terms, no hyper-diffusion/low-density diffusion (all
off by default in the C++ source too).

Confirmed from evolve_momentum.cxx: when ``state["fields"]["phi"]`` isn't
set, the entire ExB/parallel-electric-field block reduces to
``ddt(NV) = 0.0`` (the else branch), leaving exactly:

    ddt(NV) = -AA * Div_par_fvv(Nlim, V, wave_speed) - Grad_par(P)
              + momentum_source + NV_err

``NV_err`` is the correction for the density floor: V is computed as
``NV / (AA * Nlim)`` (Nlim = max(N, density_floor)) but NV is then
recalculated as ``AA * N * V`` using the *unfloored* N -- these only differ
where N < density_floor, i.e. essentially never in practice, but it's cheap
to include exactly.

At points where a field line leaves the domain through the OUTER x edge
(``transform.forward/backward.is_boundary_outer``), the plain FCI-
interpolated ``f_up``/``f_down`` are not physically meaningful -- in
hermes-3, ``sheath_boundary_parallel`` overwrites exactly these guard/
companion values (via ``setBoundary``) *before* ``evolve_momentum`` reads
them, in the same ``rhs()`` call (see ``physics/sheath_boundary_parallel.py``
's ``ion_boundary_values``). The ``*_bndry`` arguments here are that
override mechanism: when given, they replace the FCI-interpolated value at
exactly the outer-boundary-flagged points (elsewhere ignored), matching
hermes-3's real architecture rather than silently using invalid extrapolated
data there. Gated on ``is_boundary_outer`` rather than the wider
``is_boundary``: real hermes-3's
``YBoundary::init()`` never registers INNER-x crossings into
``sheath_boundary_parallel``'s iteration (``inner_x`` defaults false), so
this override must not fire there either -- see ``fci/transform.py``'s
``FCIMap.is_boundary_outer`` docstring for the full derivation.
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_lite.fci.transform import FCITransform, ydown, yup
from bsting_lite.grid.geometry import Geometry
from bsting_lite.operators.parallel import div_par_fvv, div_par_single, grad_par
from bsting_lite.operators.perpendicular import div_perp_lap_fv_index


def evolve_momentum(
    N: jnp.ndarray,
    NV: jnp.ndarray,
    P: jnp.ndarray,
    AA: float,
    geometry: Geometry,
    transform: FCITransform,
    wave_speed: jnp.ndarray | None = None,
    momentum_source: jnp.ndarray | float = 0.0,
    density_floor: float = 1e-5,
    isMMS: bool = False,
    low_n_diffuse_perp: bool = False,
    pressure_floor: float = 1e-5,
    low_p_diffuse_perp: bool = False,
    Nlim_up_bndry: jnp.ndarray | None = None,
    Nlim_down_bndry: jnp.ndarray | None = None,
    V_up_bndry: jnp.ndarray | None = None,
    V_down_bndry: jnp.ndarray | None = None,
    P_up_bndry: jnp.ndarray | None = None,
    P_down_bndry: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """ddt(NV) for a single species, no ExB/electromagnetic terms."""
    # jnp.abs(N) (see physics/rhs.py::_build_working_species's own
    # docstring for the full derivation): a steep Dirichlet density BC can
    # legitimately overshoot
    # deeply negative at a guard cell (e.g. N=-0.8) via the standard linear
    # extrapolation -- plain jnp.maximum(N, density_floor) then floors that
    # to a tiny value, artificially amplifying V=NV/Nlim there by orders of
    # magnitude and poisoning the adjacent interior cells' own momentum
    # flux (confirmed empirically as a genuine, dt-independent instability).
    Nlim = jnp.maximum(jnp.abs(N), density_floor)
    V = NV / (AA * Nlim)
    NV_err = NV * (N / Nlim - 1.0)  # zero wherever N >= density_floor

    if wave_speed is None:
        wave_speed = jnp.zeros_like(N)

    Nlim_up, Nlim_down = yup(Nlim, transform), ydown(Nlim, transform)
    # V_up/V_down must be built by interpolating V itself, not by
    # interpolating NV and Nlim separately and dividing
    # (NV_up/(AA*Nlim_up)) -- Nlim's own density-floor clamp doesn't
    # commute with that construction the same way V's does, and it does
    # not match real hermes-3's own parallel-slice propagation here.
    V_up, V_down = yup(V, transform), ydown(V, transform)
    P_up, P_down = yup(P, transform), ydown(P, transform)

    if Nlim_up_bndry is not None:
        Nlim_up = jnp.where(transform.forward.is_boundary_outer, Nlim_up_bndry, Nlim_up)
    if Nlim_down_bndry is not None:
        Nlim_down = jnp.where(transform.backward.is_boundary_outer, Nlim_down_bndry, Nlim_down)
    if V_up_bndry is not None:
        V_up = jnp.where(transform.forward.is_boundary_outer, V_up_bndry, V_up)
    if V_down_bndry is not None:
        V_down = jnp.where(transform.backward.is_boundary_outer, V_down_bndry, V_down)
    if P_up_bndry is not None:
        P_up = jnp.where(transform.forward.is_boundary_outer, P_up_bndry, P_up)
    if P_down_bndry is not None:
        P_down = jnp.where(transform.backward.is_boundary_outer, P_down_bndry, P_down)

    Bxy_up, Bxy_down = yup(geometry.Bxy, transform), ydown(geometry.Bxy, transform)
    pressure_force = grad_par(P_up, P_down, geometry.dy, geometry.g_22)

    # evolve_momentum.cxx:274-276 -- same low-density
    # perpendicular-diffusion stabilizer as evolve_density.py/
    # evolve_pressure.py, applied to NV here (not N/P), but still with a
    # density-driven coefficient. Added unconditionally after the
    # isMMS/non-isMMS ddt(NV) split in the real C++ (it's outside that
    # if/else), so computed once here and added to both branches below.
    low_n_diffuse_extra = (
        div_perp_lap_fv_index(density_floor / jnp.maximum(N, 1e-3 * density_floor), NV, geometry)
        if low_n_diffuse_perp else 0.0
    )

    # evolve_momentum.cxx:278-281 -- same operator,
    # sibling flag, pressure-driven coefficient instead of density-driven.
    # Also placed unconditionally outside the isMMS/non-isMMS split in the
    # real C++.
    low_p_diffuse_extra = (
        div_perp_lap_fv_index(
            pressure_floor / jnp.maximum(P, 1e-3 * pressure_floor), NV, geometry
        )
        if low_p_diffuse_perp else 0.0
    )

    if isMMS:
        # Real evolve_momentum.cxx: `if (isMMS) { Field3D NVV = NV * V;
        # ddt(NV) -= Div_par(NVV); }` -- the plain, single-argument
        # Coordinates::Div_par (operators/parallel.py::div_par_single), not
        # the two-arg advective form. Swaps out FV::Div_par_fvv's
        # flux-limiter/numerical-dissipation terms (not smooth enough for
        # clean MMS convergence order) for the exact analytic divergence of
        # NV*V. No separate AA factor here: NV already carries it
        # (NV = AA*N*V), unlike the else branch's `AA * Div_par_fvv(Nlim,
        # V, ...)` which multiplies N (not NV) by V.
        NVV = NV * V
        NVV_up, NVV_down = yup(NVV, transform), ydown(NVV, transform)
        if geometry.g_22_up is not None:
            J_up, J_down = geometry.J_up, geometry.J_down
            g22_up, g22_down = geometry.g_22_up, geometry.g_22_down
        else:
            J_up, J_down = yup(geometry.J, transform), ydown(geometry.J, transform)
            g22_up, g22_down = yup(geometry.g_22, transform), ydown(geometry.g_22, transform)
        advection_div = div_par_single(NVV_up, NVV_down, J_up, J_down, g22_up, g22_down, geometry.dy, geometry.J)
        return -advection_div - pressure_force + momentum_source + NV_err + low_n_diffuse_extra + low_p_diffuse_extra

    advection = div_par_fvv(
        Nlim, Nlim_up, Nlim_down, V, V_up, V_down, wave_speed,
        geometry.Bxy, Bxy_up, Bxy_down, geometry.dy, geometry.g_22,
    )

    return -AA * advection - pressure_force + momentum_source + NV_err + low_n_diffuse_extra + low_p_diffuse_extra
