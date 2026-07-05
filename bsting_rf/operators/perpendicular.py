"""Perpendicular (cross-field) divergence operator, ported from hermes-3's
own ``div_ops.cxx::Div_a_Grad_perp_upwind_flows`` -- the operator
``anomalous_diffusion.cxx`` uses for anomalous transport. This is a
different, upwind-biased operator from the plan's originally-designated
``Div_a_Grad_perp_nonorthog`` (deferred to vorticity/Laplacian, Group 8):
upwinding the diffusion coefficient at cell faces avoids the "unphysical
increases in temperature and flow" a centered scheme can produce for this
term (hermes-3's own comment).

Confirmed from source, the full operator has three flux contributions (X,
Y, Z), but only the X-flux is ported here:

- The Y-flux is ``fout = 0.25*(a+a.yup())*(J*g23 + J.yup()*g23.yup())*(...)``
  -- a pure multiple of ``g23``, which is exactly 0 for every bsting_rf FCI
  grid (grid/geometry.py: ``g12 = g23 = 0`` always). So the Y-flux is
  identically zero here, not merely small.
- The Z-flux's gradient is ``df/dz - coef*(...)`` where ``coef`` is
  proportional to ``g_23`` (also always 0 here) -- so it reduces to plain
  ``a * df/dz``. ``anomalous_diffusion.cxx`` (this operator's only caller)
  applies it exclusively to z-averaged (``DC()``-ed) profiles broadcast back
  to 3D -- genuinely constant over z -- so ``df/dz = 0`` identically too
  (this holds regardless of whether the metric itself varies with z; only
  ``f`` needs to be z-constant for this term to vanish). Both Y- and Z-flux
  vanish for this operator's one real use case, not through omission but
  because the inputs and geometry make them exactly zero.

So this module ports only the X-flux term. Unlike Y/Z, the X-flux uses the
*real*, not z-averaged, metric at each z-plane (``coord->g11(i, j, k)`` etc.
in the C++ -- z-constant ``f``/``a`` don't imply a z-independent metric), so
this operates on genuine 3D (x, y, z) arrays throughout, even though its
only caller's ``f``/``a`` happen to be z-constant. If a future component
needs a real Y/Z perpendicular flux, those terms would need porting
properly at that point -- this is deliberately not a general operator.
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_rf.config.normalization import Normalization
from bsting_rf.grid.geometry import Geometry


def _shift_x_up(a: jnp.ndarray) -> jnp.ndarray:
    """a[i+1], with the last row duplicated (never read -- see
    div_a_grad_perp_upwind_x's boundary-handling note)."""
    return jnp.concatenate([a[1:], a[-1:]], axis=0)


def _shift_x_down(a: jnp.ndarray) -> jnp.ndarray:
    """a[i-1], with the first row duplicated (never read, x=0 is a guard
    column, always outside interior_x)."""
    return jnp.concatenate([a[:1], a[:-1]], axis=0)


def _roll_z_up(a: jnp.ndarray) -> jnp.ndarray:
    """a[k+1], periodic (z has no guard cells)."""
    return jnp.roll(a, -1, axis=2)


def _roll_z_down(a: jnp.ndarray) -> jnp.ndarray:
    """a[k-1], periodic."""
    return jnp.roll(a, 1, axis=2)


def div_a_grad_perp_upwind_x(
    a: jnp.ndarray,
    f: jnp.ndarray,
    g11: jnp.ndarray,
    J: jnp.ndarray,
    dx: jnp.ndarray,
) -> jnp.ndarray:
    """Div(a * Grad_perp(f)), X-direction only -- see module docstring.
    All arguments are (x, y, z) arrays (x is axis 0).

    x has real guard cells (not FCI-periodic), so face i is the boundary
    between grid points i and i+1, computed here for every i in
    [0, nx-2] -- callers should only trust the result at
    ``interior_x = slice(mxg, nx - mxg)``, exactly as every other operator
    in this project requires (the outermost face, index 0, is never
    computed by hermes-3's own loop either, since it starts one guard cell
    inside the domain).
    """
    a_xp = _shift_x_up(a)
    f_xp = _shift_x_up(f)
    g11_xp = _shift_x_up(g11)
    J_xp = _shift_x_up(J)
    dx_xp = _shift_x_up(dx)

    gradient = (J * g11 + J_xp * g11_xp) * (f_xp - f) / (dx + dx_xp)
    a_upwind = jnp.where(gradient > 0, a_xp, a)
    face_flux = gradient * a_upwind  # face_flux[i]: flux from cell i to cell i+1

    face_flux_left = jnp.concatenate([jnp.zeros_like(face_flux[:1]), face_flux[:-1]], axis=0)
    return (face_flux - face_flux_left) / (dx * J)


def div_a_grad_perp_fv(
    a: jnp.ndarray,
    f: jnp.ndarray,
    fac_XX: jnp.ndarray,
    fac_XZ: jnp.ndarray,
    fac_ZX: jnp.ndarray,
    fac_ZZ: jnp.ndarray,
    volume: jnp.ndarray,
    upwind: bool = False,
) -> jnp.ndarray:
    """Genuine 3D (x, z, at fixed y) non-orthogonal perpendicular divergence
    Div(a * Grad_perp(f)), ported from hermes-3's own ``div_ops.cxx``
    ``FCI::dagp_fv`` class -- the operator ``anomalous_diffusion_3d.cxx``
    (used by every real FCI example, unlike the z-averaged
    ``anomalous_diffusion``/``div_a_grad_perp_upwind_x`` above) actually
    calls. Unlike that simpler operator, this one does *not* assume z-
    averaged inputs, so the X-Z cross term (``g13``, generically nonzero for
    FCI -- only ``g12``/``g23`` are 0) is real and included.

    ``fac_XX``/``fac_XZ``/``fac_ZX``/``fac_ZZ``/``volume`` are precomputed,
    y-plane-local geometric factors -- see ``dagp_fv_factors_from_geometry``
    for bsting_rf's own derivation, or ``resolve_dagp_fv_factors`` to prefer
    a grid file's own (Zoidberg-computed) values when present. ``fac_XX``
    lives at the X-face between (x, z) and (x+1, z); ``fac_ZZ`` at the
    Z-face between (x, z) and (x, z+1) -- same convention as every other
    face-quantity in this project (cellarea_yup, g_22_cell_yhigh, ...).

    Confirmed from source: this operator consumes plain *index-space*
    differences (``f[i+1] - f[i]``, no ``/dx``) -- the real-space grid
    spacing is baked into the ``fac_*`` factors themselves, not applied
    here. x has real guard cells (not periodic); z is periodic. As with
    every x-direction operator in this project, only
    ``interior_x = slice(mxg, nx - mxg)`` is trustworthy.
    """
    f_xp, f_xm = _shift_x_up(f), _shift_x_down(f)
    a_xp = _shift_x_up(a)
    f_zp, f_zm = _roll_z_up(f), _roll_z_down(f)
    a_zp = _roll_z_up(a)

    # X-flux, at the face between (x, z) and (x+1, z)
    dx_ = f_xp - f
    dz_at_xface = 0.5 * (_roll_z_up(f) - _roll_z_down(f) + _roll_z_up(f_xp) - _roll_z_down(f_xp))
    av_x = jnp.where(dx_ > 0, a_xp, a) if upwind else 0.5 * (a + a_xp)
    xflux = -(fac_XX * dx_ + fac_XZ * dz_at_xface) * av_x

    # Z-flux, at the face between (x, z) and (x, z+1)
    dz_ = f_zp - f
    dx_at_zface = 0.5 * (f_xp - f_xm + _shift_x_up(f_zp) - _shift_x_down(f_zp))
    av_z = jnp.where(dz_ > 0, a_zp, a) if upwind else 0.5 * (a + a_zp)
    zflux = -(fac_ZX * dx_at_zface + fac_ZZ * dz_) * av_z

    result = (_shift_x_down(xflux) - xflux) + (_roll_z_down(zflux) - zflux)
    return result / volume


def dagp_fv_factors_from_geometry(geometry: Geometry) -> dict[str, jnp.ndarray]:
    """Derive fac_XX/XZ/ZX/ZZ/volume from bsting_rf's own rebuilt metric
    tensor, as a face-averaged-metric finite-volume approximation --
    ``fac_XX/XZ`` at the X-face, ``fac_ZX/ZZ`` at the Z-face, matching every
    other face-averaged geometric quantity in this project.

    Known limitation, not yet resolved: checked against Zoidberg's own
    ``dagp_fv_XX``/etc (written into the grid file by
    ``stencil_dagp_fv.py``, which computes these factors via exact per-face
    polygon-tracing + a per-cell 2x2 linear solve -- a genuinely different,
    more elaborate construction than a face-averaged metric) on the only
    grids available in this project so far (straight-slab MMS test grids
    with g11=g33=J=1, g13=0 exactly). On those grids this function returns
    the expected constants (fac_XX=fac_ZZ=1, fac_XZ=fac_ZX=0), but
    Zoidberg's own fac_XX/fac_ZZ there are neither constant (fac_XX ranges
    ~0.72-0.78, fac_ZZ ~1.95-2.05 across x) nor close to 1 -- a real,
    unresolved discrepancy, most likely because Zoidberg's per-face solve
    bakes in real grid-spacing/area normalization this face-averaged-metric
    formula doesn't capture. (This is a separate question from
    ``dagp_fv_volume``'s normalization, which *is* resolved -- see
    ``resolve_dagp_fv_factors``.) Resolving this needs either a deeper read
    of ``stencil_dagp_fv.py``'s exact normalization or a genuinely curved
    test grid to disambiguate -- tracked as a follow-up, not silently swept
    aside (``resolve_dagp_fv_factors`` will correctly raise on this grid
    rather than pretend the two agree).
    """
    J, g11, g13, g33 = geometry.J, geometry.g11, geometry.g13, geometry.g33
    dx, dy, dz = geometry.dx, geometry.dy, geometry.dz

    Jg11, Jg13, Jg33 = J * g11, J * g13, J * g33

    fac_XX = 0.5 * (Jg11 + _shift_x_up(Jg11))
    fac_XZ = 0.5 * (Jg13 + _shift_x_up(Jg13))
    fac_ZX = 0.5 * (Jg13 + _roll_z_up(Jg13))
    fac_ZZ = 0.5 * (Jg33 + _roll_z_up(Jg33))
    volume = J * dx * dy * dz

    return {"XX": fac_XX, "XZ": fac_XZ, "ZX": fac_ZX, "ZZ": fac_ZZ, "volume": volume}


def resolve_dagp_fv_factors(
    geometry: Geometry,
    normalization: Normalization,
    grid_dagp_fv: dict[str, jnp.ndarray] | None = None,
    rtol: float = 1e-2,
    atol: float = 1e-8,
) -> dict[str, jnp.ndarray]:
    """Resolve the dagp_fv_* factors to actually use: prefer a grid file's
    own (Zoidberg-computed) values when given and consistent with
    bsting_rf's own metric-derived values (within ``rtol``/``atol``);
    raise if they disagree beyond tolerance (per this project's "rebuild
    geometry, cross-check against the file" policy -- see
    grid/gridfile.py::load_dagp_fv_fields); fall back to the derived values
    if the grid didn't provide them at all.

    ``grid_dagp_fv["volume"]`` is divided by ``rho_s0**2`` before use --
    confirmed from source (``FCI::getDagp_fv`` in div_ops.cxx does
    ``*dagp *= rho_s0``, and ``dagp_fv::operator*=`` divides *only*
    ``volume`` by ``fac*fac`` -- i.e. hermes-3 itself treats the raw grid-
    file ``volume`` as needing this one normalization, unlike
    ``fac_XX``/``fac_XZ``/``fac_ZX``/``fac_ZZ``, which it uses completely
    unmodified). Confirmed empirically too: without this factor, this
    port's own ``div_a_grad_perp_fv`` disagreed with a real hermes-3 run by
    a suspiciously clean constant ratio that turned out to be exactly
    ``1/rho_s0**2``.
    """
    derived = dagp_fv_factors_from_geometry(geometry)
    if grid_dagp_fv is None:
        return derived

    grid_dagp_fv = dict(grid_dagp_fv)
    if "volume" in grid_dagp_fv:
        grid_dagp_fv["volume"] = jnp.asarray(grid_dagp_fv["volume"]) / normalization.rho_s0**2

    resolved = {}
    for key, derived_val in derived.items():
        file_val = grid_dagp_fv.get(key)
        if file_val is None:
            resolved[key] = derived_val
            continue
        file_val = jnp.asarray(file_val)
        if not jnp.allclose(file_val, derived_val, rtol=rtol, atol=atol):
            max_diff = float(jnp.max(jnp.abs(file_val - derived_val)))
            raise ValueError(
                f"dagp_fv_{key} from the grid file disagrees with bsting_rf's own "
                f"metric-derived value beyond tolerance (rtol={rtol}, atol={atol}, "
                f"max abs diff={max_diff:.3e}). Not using either silently -- see "
                f"dagp_fv_factors_from_geometry's docstring for known context."
            )
        resolved[key] = file_val
    return resolved
