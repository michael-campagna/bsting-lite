"""Finite-volume parallel advection, ported from hermes-3's own
``include/div_ops.hxx::Div_par_mod`` (NOT BOUT-dev's ``FV::Div_par``/
``Div_par_mod`` -- hermes-3 defines its own version). This is the operator
actually used by nearly every ``evolve_*`` component (density, momentum,
pressure, energy, neutrals, ...) for parallel advection, so it matters more
than the plain ``operators.parallel.div_par`` ported earlier.

Confirmed from source: ``Div_par_mod``'s generic (non-FCI) branch runs a
flux-limited upwind/Lax-Friedrichs scheme (the ``MC`` slope limiter, wave-
speed blending) -- but its **FCI branch is a separate, much simpler code
path** (``div_ops.hxx`` lines ~587-655) that never applies any slope limiter
at all. For the default ``dissipative=false`` case it's just a symmetric
midpoint-average flux; ``dissipative=true`` adds Lax-Friedrichs-style
upwind dissipation using a local max wave speed, reverting to the midpoint
average at domain boundaries. So despite the class name and the non-FCI
branch's complexity, no limiter porting is needed for bsting_lite's FCI-only
scope.

The needed cell-face-area/volume geometry (``cellvolume``, ``cellarea_yup``,
``cellarea_ydown``) is hermes-3-specific setup, not BOUT-dev core -- traced
to ``hermes-3.cxx``'s FCI normalization block:
    J_perp = sqrt(g_11 * g_33 - g_13^2)                     (grid/geometry.py)
    By_cell_yhigh = 0.5 * (Bxy + Bxy.yup())
    By_cell_ylow  = 0.5 * (Bxy + Bxy.ydown())
    cellarea_yup   = J_perp * dx * dz * Bxy / By_cell_yhigh
    cellarea_ydown = J_perp * dx * dz * Bxy / By_cell_ylow
    cellvolume     = J * dx * dy * dz
``has_bndry_yup``/``has_bndry_ydown`` (points where the field line leaves the
domain, or there's no y+-1 plane at all) are exactly
``fci.transform.FCIMap.is_boundary`` for the forward/backward maps
respectively -- confirmed against hermes-3.cxx's own construction, which
iterates the same parallel-boundary-region points FCITransform builds.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from bsting_lite.fci.transform import FCITransform, ydown, yup
from bsting_lite.grid.geometry import Geometry


@dataclass(frozen=True)
class FVGeometry:
    cellvolume: jnp.ndarray
    cellarea_yup: jnp.ndarray
    cellarea_ydown: jnp.ndarray
    has_bndry_yup: jnp.ndarray
    has_bndry_ydown: jnp.ndarray
    g_22_cell_yhigh: jnp.ndarray
    g_22_cell_ylow: jnp.ndarray


jax.tree_util.register_dataclass(
    FVGeometry,
    data_fields=[
        "cellvolume", "cellarea_yup", "cellarea_ydown",
        "has_bndry_yup", "has_bndry_ydown",
        "g_22_cell_yhigh", "g_22_cell_ylow",
    ],
    meta_fields=[],
)


def build_fv_geometry(geometry: Geometry, transform: FCITransform) -> FVGeometry:
    Bxy = geometry.Bxy

    Bxy_up = yup(Bxy, transform)
    Bxy_up = jnp.where(jnp.abs(Bxy_up) < 1e-3, Bxy, Bxy_up)
    Bxy_down = ydown(Bxy, transform)
    Bxy_down = jnp.where(jnp.abs(Bxy_down) < 1e-3, Bxy, Bxy_down)

    by_cell_yhigh = 0.5 * (Bxy + Bxy_up)
    by_cell_ylow = 0.5 * (Bxy + Bxy_down)

    cellarea_yup = geometry.J_perp * geometry.dx * geometry.dz * Bxy / by_cell_yhigh
    cellarea_ydown = geometry.J_perp * geometry.dx * geometry.dz * Bxy / by_cell_ylow
    cellvolume = geometry.J * geometry.dx * geometry.dy * geometry.dz

    # Cell-face-averaged g_22, needed by Div_par_K_Grad_par_mod. hermes-3.cxx
    # tries to load g_22_cell_ylow/yhigh from the grid file first (rare --
    # not present on any grid checked so far), falling back to
    # 0.5*(g_22 + g_22.yup()) -- but g_22.yup() itself must come from the
    # grid file's forward_g_22 (real hermes-3 never obtains parallel
    # metric slices by interpolation, see grid/gridfile.py::
    # load_parallel_metric_fields), not from FCI-interpolating this
    # project's own base-plane g_22 the way a genuine field like N/P/V is
    # interpolated. Found 2026-07-06 -- see evolve_pressure.py's identical
    # fix and PARITY.md for the validated impact on Div_par(V).
    g_22 = geometry.g_22
    if geometry.g_22_up is not None:
        g_22_up, g_22_down = geometry.g_22_up, geometry.g_22_down
    else:
        g_22_up = yup(g_22, transform)
        g_22_down = ydown(g_22, transform)
    g_22_cell_yhigh = 0.5 * (g_22 + g_22_up)
    g_22_cell_ylow = 0.5 * (g_22 + g_22_down)

    return FVGeometry(
        cellvolume=cellvolume,
        cellarea_yup=cellarea_yup,
        cellarea_ydown=cellarea_ydown,
        has_bndry_yup=transform.forward.is_boundary,
        has_bndry_ydown=transform.backward.is_boundary,
        g_22_cell_yhigh=g_22_cell_yhigh,
        g_22_cell_ylow=g_22_cell_ylow,
    )


def div_par_mod(
    f: jnp.ndarray,
    v: jnp.ndarray,
    wave_speed: jnp.ndarray,
    transform: FCITransform,
    fv_geometry: FVGeometry,
    dissipative: bool = False,
    bndry_flux: bool = True,
    f_up_bndry: jnp.ndarray | None = None,
    f_down_bndry: jnp.ndarray | None = None,
    v_up_bndry: jnp.ndarray | None = None,
    v_down_bndry: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Finite-volume parallel divergence of v*f. Returns (ddt contribution,
    flow_ylow diagnostic), matching Div_par_mod's (return value, out-param).

    ``*_bndry`` are the same boundary-override mechanism evolve_momentum.py
    builds inline (see its module docstring) -- when given, they replace
    the FCI-interpolated ``f``/``v`` companion at exactly the boundary-
    flagged points. Needed by physics/neutral_mixed.py, whose own wall
    boundary condition (a plain reflecting wall, not the ion Bohm
    condition) evolve_density/evolve_pressure don't otherwise expose a way
    to apply.
    """
    f_up, f_down = yup(f, transform), ydown(f, transform)
    v_up, v_down = yup(v, transform), ydown(v, transform)

    if f_up_bndry is not None:
        f_up = jnp.where(transform.forward.is_boundary, f_up_bndry, f_up)
    if f_down_bndry is not None:
        f_down = jnp.where(transform.backward.is_boundary, f_down_bndry, f_down)
    if v_up_bndry is not None:
        v_up = jnp.where(transform.forward.is_boundary, v_up_bndry, v_up)
    if v_down_bndry is not None:
        v_down = jnp.where(transform.backward.is_boundary, v_down_bndry, v_down)

    cellarea_yup = fv_geometry.cellarea_yup
    cellarea_ydown = fv_geometry.cellarea_ydown
    has_bndry_yup = fv_geometry.has_bndry_yup
    has_bndry_ydown = fv_geometry.has_bndry_ydown

    flux_up_midpoint = 0.25 * (f + f_up) * (v + v_up) * cellarea_yup
    flux_down_midpoint = 0.25 * (f + f_down) * (v + v_down) * cellarea_ydown

    if dissipative:
        amax = jnp.maximum(jnp.maximum(wave_speed, jnp.abs(v)), jnp.maximum(jnp.abs(v_up), jnp.abs(v_down)))
        flux_up = 0.5 * (f * (v + amax) + f_up * (v_up - amax)) * cellarea_yup
        flux_down = 0.5 * (f * (v - amax) + f_down * (v_down + amax)) * cellarea_ydown
        flux_up = jnp.where(has_bndry_yup, flux_up_midpoint, flux_up)
        flux_down = jnp.where(has_bndry_ydown, flux_down_midpoint, flux_down)
    else:
        flux_up = flux_up_midpoint
        flux_down = flux_down_midpoint

    if not bndry_flux:
        flux_up = jnp.where(has_bndry_yup, 0.0, flux_up)
        flux_down = jnp.where(has_bndry_ydown, 0.0, flux_down)

    flow_ylow = jnp.where(
        has_bndry_yup,
        flux_up / fv_geometry.cellvolume,
        jnp.where(has_bndry_ydown, flux_down / fv_geometry.cellvolume, 0.0),
    )

    result = (flux_up - flux_down) / fv_geometry.cellvolume
    return result, flow_ylow


def div_par_k_grad_par_mod(
    k: jnp.ndarray,
    f: jnp.ndarray,
    dy: jnp.ndarray,
    transform: FCITransform,
    fv_geometry: FVGeometry,
    bndry_flux: bool = True,
    k_up: jnp.ndarray | None = None,
    k_down: jnp.ndarray | None = None,
    f_up: jnp.ndarray | None = None,
    f_down: jnp.ndarray | None = None,
    monotonic: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Div(k * Grad_par(f)), ported from hermes-3's own
    ``div_ops.cxx::Div_par_K_Grad_par_mod`` (FCI branch) -- the parallel heat
    conduction operator used by ``evolve_pressure``'s ``thermal_conduction``
    term (k = kappa_par, f = temperature). Returns (ddt contribution,
    flow_ylow diagnostic), matching the C++ (return value, out-param).

    Unlike ``Div_par_mod``, the cell-face gradient here is normalized by the
    cell-face-averaged ``sqrt(g_22)`` (``fv_geometry.g_22_cell_yhigh/ylow``),
    not the cell-centre one -- confirmed from source, this is deliberate
    (the comment there notes only B/dy/g_22 can be safely averaged between
    y-planes for this operator, since J may not be).

    ``k_up``/``k_down``/``f_up``/``f_down`` are an override mechanism for
    callers whose ``k``/``f`` are themselves a product or ratio of other
    tracked fields (e.g. ion_viscosity's ``eta / Bxy``, ``sqrt(Bxy) * V``).
    Found 2026-07-06: BOUT-dev's ``Field3D::operator/``/``operator*``
    propagate parallel slices as ``(a/b).yup() = a.yup() / b.yup()`` (and
    likewise for ``*``) -- dividing/multiplying the two operands' *already
    separately interpolated* slices, NOT interpolating the combined
    quotient/product field as a single field. Since FCI (Hermite-spline)
    interpolation doesn't commute with division/multiplication on a
    genuinely curved grid (`interp(a/b) != interp(a)/interp(b)` in
    general), computing ``k = a/b`` first and then calling plain
    ``yup(k, transform)`` (this function's default when no override is
    given) gives a different, measurably wrong answer on curved grids --
    confirmed via direct hermes-3 instrumentation, isolating a
    ~3.8e-5-relative residual in `ion_viscosity`'s momentum contribution to
    exactly this. Callers building `k`/`f` from other fields via `*`/`/`
    must interpolate the *factors* separately and pass the combined
    up/down values in through these overrides instead of relying on this
    function's own (otherwise-correct, for a directly-tracked field like
    `kappa_par` or `T`) interpolation of `k`/`f` themselves.

    ``monotonic`` (task #214): ports BOUT-dev's opt-in
    ``XZMonotonicHermiteSpline`` (see ``fci/interpolation.py::
    apply_fci_interp``'s docstring for the full derivation) to this
    operator's own default (non-overridden) ``k``/``f`` interpolation only
    -- found root-causing a real bsting_lite divergence where ``kappa_par``
    (floor-clamped to exactly 0 at one isolated point once its species'
    pressure drifted slightly negative there) developed a sharp local kink
    that made the plain cubic spline overshoot to a wildly wrong-signed
    ``k_down`` at a nearby point, corrupting the conduction flux's sign.
    Does not apply to the override slots (``k_up``/``k_down``/``f_up``/
    ``f_down``) -- those callers (``ion_viscosity.py``) interpolate their
    own factors separately and are unaffected by this specific failure mode.
    """
    if k_up is None:
        k_up = yup(k, transform, monotonic=monotonic)
    if k_down is None:
        k_down = ydown(k, transform, monotonic=monotonic)
    if f_up is None:
        f_up = yup(f, transform, monotonic=monotonic)
    if f_down is None:
        f_down = ydown(f, transform, monotonic=monotonic)

    cellarea_yup = fv_geometry.cellarea_yup
    cellarea_ydown = fv_geometry.cellarea_ydown
    has_bndry_yup = fv_geometry.has_bndry_yup
    has_bndry_ydown = fv_geometry.has_bndry_ydown

    gradient_up = (f_up - f) / (dy * jnp.sqrt(fv_geometry.g_22_cell_yhigh))
    gradient_down = (f - f_down) / (dy * jnp.sqrt(fv_geometry.g_22_cell_ylow))

    flux_up = 0.5 * (k + k_up) * cellarea_yup * gradient_up
    flux_down = 0.5 * (k + k_down) * cellarea_ydown * gradient_down

    if not bndry_flux:
        flux_up = jnp.where(has_bndry_yup, 0.0, flux_up)
        flux_down = jnp.where(has_bndry_ydown, 0.0, flux_down)

    flow_ylow = jnp.where(
        has_bndry_yup,
        flux_up / fv_geometry.cellvolume,
        jnp.where(has_bndry_ydown, flux_down / fv_geometry.cellvolume, 0.0),
    )

    result = (flux_up - flux_down) / fv_geometry.cellvolume
    return result, flow_ylow
