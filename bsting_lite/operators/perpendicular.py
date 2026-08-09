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
  -- a pure multiple of ``g23``, which is exactly 0 for every bsting_lite FCI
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

from bsting_lite.config.normalization import Normalization
from bsting_lite.grid.geometry import Geometry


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


def _ddx_c2(f: jnp.ndarray, dx: jnp.ndarray) -> jnp.ndarray:
    return (_shift_x_up(f) - _shift_x_down(f)) / (2.0 * dx)


def _ddz_c2(f: jnp.ndarray, dz: jnp.ndarray) -> jnp.ndarray:
    return (_roll_z_up(f) - _roll_z_down(f)) / (2.0 * dz)


def _d2dx2_c2(f: jnp.ndarray, dx: jnp.ndarray) -> jnp.ndarray:
    return (_shift_x_up(f) - 2.0 * f + _shift_x_down(f)) / (dx * dx)


def _d2dz2_c2(f: jnp.ndarray, dz: jnp.ndarray) -> jnp.ndarray:
    return (_roll_z_up(f) - 2.0 * f + _roll_z_down(f)) / (dz * dz)


def _d2dxdz_c2(f: jnp.ndarray, dx: jnp.ndarray, dz: jnp.ndarray) -> jnp.ndarray:
    """``D2DXDZ(f) = DDZ(DDX(f))`` -- confirmed from BOUT-dev's own
    ``derivs.cxx::D2DXDZ`` (a nested first-derivative call, not a direct
    4-point stencil formula), though the two are algebraically identical
    for the C2 stencils used throughout this project."""
    return _ddz_c2(_ddx_c2(f, dx), dz)


def div_a_grad_perp_curv(b: jnp.ndarray, a: jnp.ndarray, geometry: Geometry) -> jnp.ndarray:
    """``Div_a_Grad_perp_curv(b, a)``, ported from hermes-3's own
    ``div_ops.cxx`` -- the alternate, plain-finite-difference perpendicular
    divergence operator ``anomalous_diffusion_3d.cxx``/``neutral_mixed.cxx``
    switch to when ``use_finite_difference=true`` (both real default
    ``false``, using the finite-volume ``dagp_fv``/``div_a_grad_perp_fv``
    instead -- see this module's own ``div_a_grad_perp_fv`` and
    ``physics/anomalous_diffusion_3d.py``).

    Confirmed from source (``div_ops.cxx::Div_a_Grad_perp_curv``), this is
    the product-rule expansion of ``(1/J) * div(J * b * grad_perp(a))`` in
    the non-orthogonal x-z metric (``g11``/``g33``/``g13`` -- FCI's
    ``g12``/``g23`` are always 0), built directly from plain second-order
    central differences (``DDX``/``DDZ``/``D2DX2``/``D2DZ2``/``D2DXDZ``,
    BOUT-dev's default ``"C2"`` method) rather than a finite-volume flux
    balance -- genuinely a different discretization of the same continuous
    operator, not just a different implementation of the same stencil (this
    is exactly what the two solutions' growing disagreement at coarser
    resolution in ``mms_chebyshev_own_convergence.py``-style comparisons
    would be expected to show).

    Purely 2D (x, z) at each y-plane -- the real C++ operates on axisymmetric
    (z-averaged before this call, when the caller wants that) profiles, so
    there is no y-derivative here, matching ``anomalous_diffusion_3d.py``'s
    own "diffusion operates on 2D (axisymmetric) profiles" note. Callers are
    responsible for the same guard-row masking ``div_a_grad_perp_fv``'s own
    callers already apply (this operator has no volume factor to blow up at
    the guard rows, but the edge-duplicated ``_shift_x_up``/``_shift_x_down``
    values at the very last guard row are still meaningless there).
    """
    J, g11, g33, g13 = geometry.J, geometry.g11, geometry.g33, geometry.g13
    dx, dz = geometry.dx, geometry.dz

    Jg11b = J * g11 * b
    Jg33b = J * g33 * b
    Jg13b = J * g13 * b

    tmp = (_ddx_c2(Jg11b, dx) * _ddx_c2(a, dx) + Jg11b * _d2dx2_c2(a, dx)) / J
    tmp = tmp + (_ddz_c2(Jg33b, dz) * _ddz_c2(a, dz) + Jg33b * _d2dz2_c2(a, dz)) / J
    tmp = tmp + (
        _ddx_c2(Jg13b, dx) * _ddz_c2(a, dz)
        + Jg13b * _d2dxdz_c2(a, dx, dz) * 2.0
        + _ddz_c2(Jg13b, dz) * _ddx_c2(a, dx)
    ) / J
    return tmp


def div_perp_lap_fv_index(a: jnp.ndarray, f: jnp.ndarray, geometry: Geometry) -> jnp.ndarray:
    """``Div_Perp_Lap_FV_Index(as, fs, xflux)``, ported from hermes-3's own
    ``div_ops.cxx:583`` -- the X-Z index-space diffusion operator
    ``low_n_diffuse_perp`` (and ``low_p_diffuse_perp``/``low_T_diffuse_perp``)
    uses in ``evolve_density.cxx``/``evolve_momentum.cxx``/
    ``evolve_pressure.cxx`` to add strong diffusion wherever a species'
    density (or pressure) drops near its floor, "in order to help prevent
    negative density regions" (the real C++'s own comment on the sibling
    ``low_n_diffuse`` flag). Purely a numerical stabilizer, not physics --
    its coefficient (``density_floor / floor(N, 1e-3*density_floor)`` at
    the call site, not baked into this operator) is what actually encodes
    "only matters near the floor"; this function just applies whatever
    coefficient ``a`` it's given as a conservative X-Z flux-difference
    diffusion of ``f``.

    ``xflux`` (the real C++'s third parameter) is NOT ported: confirmed by
    direct read of ``div_ops.cxx:583-636`` that it is a genuinely unused
    parameter in the real function body -- appears only in the signature,
    never referenced -- so every call site's choice of ``true``/``false``/
    ``bndry_flux`` for it is a no-op in real hermes-3 itself, not just
    something safe to drop here.

    **Ported bug-for-bug, not "fixed"**: the real C++'s X-direction flux
    terms ("Flow right"/"Flow left") correctly face-average the Jacobian
    and grid spacing between neighboring cells (``J(i+1)+J(i)``,
    ``dx(i+1)+dx(i)``) -- but the Z-direction terms ("Flow up"/"Flow
    down") use ``J(i,j,kp)+J(i,j,kp)`` (the SAME z-neighbor's Jacobian
    counted twice, not an average with the current cell's own ``J``) and
    ``dx(i-1,j,kp)+dx(i,j,kp)`` (mixing in an X-direction index shift that
    has no business in a pure Z-flux term). This reads as a copy-paste
    artifact from the X-block immediately above it in the source, adapted
    for Z but left with stale X-shaped indexing. It matters here (unlike
    on an axisymmetric tokamak grid) because a genuine 3D stellarator/FCI
    Jacobian *can* vary with the toroidal (z) angle -- this project's
    validation bar is bit-for-bit agreement with real hermes-3's own
    dumped output whenever this flag is enabled, so the quirk is
    reproduced exactly rather than silently corrected.

    Purely X-Z at each y-plane (no y-coupling at all, confirmed from the
    C++'s own loop structure -- ``j`` only indexes into 3D arrays, never
    shifted) -- matching every other perpendicular operator in this
    module's "operates independently at each y" convention. As with every
    x-direction operator here, only ``interior_x = slice(mxg, nx - mxg)``
    is trustworthy (the real C++ loop only runs ``i`` from
    ``mesh->xstart`` to ``mesh->xend``, i.e. the same interior range).
    """
    J, dx = geometry.J, geometry.dx

    a_xp, a_xm = _shift_x_up(a), _shift_x_down(a)
    f_xp, f_xm = _shift_x_up(f), _shift_x_down(f)
    J_xp, J_xm = _shift_x_up(J), _shift_x_down(J)
    dx_xp, dx_xm = _shift_x_up(dx), _shift_x_down(dx)

    a_zp, a_zm = _roll_z_up(a), _roll_z_down(a)
    f_zp, f_zm = _roll_z_up(f), _roll_z_down(f)
    J_zp, J_zm = _roll_z_up(J), _roll_z_down(J)
    # dx(i-1, j, k+-1) / dx(i, j, k+-1) -- the C++'s own stray X-shift, see docstring.
    dx_xm_zp, dx_zp = _roll_z_up(dx_xm), _roll_z_up(dx)
    dx_xm_zm, dx_zm = _roll_z_down(dx_xm), _roll_z_down(dx)

    gR = f_xp - f
    gL = f - f_xm
    gU = f_zp - f
    gD = f - f_zm

    flux_r = gR * 0.25 * (J_xp + J) * (dx_xp + dx) * (a_xp + a)
    flux_l = gL * 0.25 * (J_xm + J) * (dx_xm + dx) * (a_xm + a)
    flux_u = gU * 0.25 * (J_zp + J_zp) * (dx_xm_zp + dx_zp) * (a + a_zp)
    flux_d = gD * 0.25 * (J_zm + J_zm) * (dx_xm_zm + dx_zm) * (a + a_zm)

    return (flux_r - flux_l + flux_u - flux_d) / (dx * J)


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
    for bsting_lite's own derivation, or ``resolve_dagp_fv_factors`` to prefer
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
    """Approximate fac_XX/XZ/ZX/ZZ/volume from bsting_lite's own rebuilt
    metric tensor, as a face-averaged-metric finite-volume formula --
    ``fac_XX/XZ`` at the X-face, ``fac_ZX/ZZ`` at the Z-face, matching every
    other face-averaged geometric quantity in this project. This is a
    **fallback only**, used when a grid file doesn't carry Zoidberg's own
    dagp_fv_* fields -- see ``resolve_dagp_fv_factors``, which prefers the
    file's values whenever they're present, the same way this project
    already trusts ``Bxy`` from the file rather than re-deriving it.

    Investigated on both a flat (straight-slab MMS, g11=g33=J=1, g13=0) and
    a real curved stellarator grid (Helios, nx=128 ny=60 nz=512): this
    formula does *not* match Zoidberg's own dagp_fv_XX/XZ/ZX/ZZ, and the
    mismatch is a real algorithmic difference, not a missing normalization
    constant -- confirmed by reading ``stencil_dagp_fv.py``, which computes
    these factors via a fundamentally different construction: cubic
    bivariate-spline interpolation of the (x,z)->(R,Z) map
    (``StructuredPoloidalGrid``), 12-point Green's-theorem boundary
    integration per face, and a per-face 2x2 linear solve for the flux
    coefficients -- not a metric tensor evaluated at cell centres. The two
    only agree in the continuum limit, not on any grid actually used in
    practice (on Helios the ratio between this formula and Zoidberg's own
    values holds suspiciously *constant* -- ~4.1x for XX, ~2.05x for
    XZ/ZX, ~0.26x for ZZ -- across seven orders of magnitude of metric
    variation, ruling out a curvature-dependent error and pointing at a
    structurally different construction instead). Exactly matching
    Zoidberg would mean re-implementing its spline+boundary-integration
    algorithm -- judged disproportionate to one operator's setup cost;
    trusting the file (like Bxy) is the deliberate choice instead.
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
) -> dict[str, jnp.ndarray]:
    """Resolve the dagp_fv_* factors to actually use: trust a grid file's
    own (Zoidberg-computed) values whenever it has them -- these are a
    precomputed discretization artifact tied to Zoidberg's own spline-based
    construction (see ``dagp_fv_factors_from_geometry``'s docstring for why
    bsting_lite doesn't try to re-derive them), the same way ``Bxy`` is
    already trusted from the file rather than recomputed. Only falls back
    to the metric-derived approximation -- with a loud warning, since it's
    known to disagree with Zoidberg's real construction on every grid
    checked so far -- when the grid doesn't provide these fields at all.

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
    if grid_dagp_fv is None:
        import warnings

        warnings.warn(
            "Grid file has no dagp_fv_* fields -- falling back to "
            "dagp_fv_factors_from_geometry's metric-tensor approximation, "
            "which is known to disagree with Zoidberg's own construction "
            "(not just floating-point noise -- see its docstring). Prefer "
            "a grid file that carries these fields when at all possible.",
            stacklevel=2,
        )
        return dagp_fv_factors_from_geometry(geometry)

    resolved = {k: jnp.asarray(v) for k, v in grid_dagp_fv.items()}
    if "volume" in resolved:
        resolved["volume"] = resolved["volume"] / normalization.rho_s0**2
    return resolved


def arakawa_bracket(f: jnp.ndarray, g: jnp.ndarray, dx: jnp.ndarray, dz: jnp.ndarray) -> jnp.ndarray:
    """The energy-conserving Arakawa Poisson bracket {f, g}, ported from
    BOUT-dev's own ``difops.cxx`` (``BRACKET_ARAKAWA`` case of ``bracket()``)
    -- the scheme ``diamagnetic_drift_fci.cxx`` uses for its
    ``bracket(logB, T*N/q, BRACKET_ARAKAWA)`` term. Per-y-plane, real
    (non-periodic) x, periodic z -- as with every other x-direction operator
    in this project, only ``interior_x = slice(mxg, nx - mxg)`` is
    trustworthy, and since this reads x-1/x+1 directly with no FCI-boundary
    flagging, a point's own x-neighbours must also be real interior points
    (i.e. ``slice(mxg + 1, nx - mxg - 1)``, matching
    ``div_a_grad_perp_fv``'s own "doubly safe interior_x" note).

    Confirmed from source: this consumes plain index-space differences
    (``f[i+1] - f[i]``, not divided by dx/dz beforehand) -- exactly the
    ``(12*dx*dz)`` normalization applied once at the end, matching the C++'s
    ``spacingFactor = 1/(12*dz*dx)``.
    """
    Fxp, Fxm = _shift_x_up(f), _shift_x_down(f)
    Fzp, Fzm = _roll_z_up(f), _roll_z_down(f)
    Fxpzp, Fxpzm = _roll_z_up(Fxp), _roll_z_down(Fxp)
    Fxmzp, Fxmzm = _roll_z_up(Fxm), _roll_z_down(Fxm)

    Gxp, Gxm = _shift_x_up(g), _shift_x_down(g)
    Gzp, Gzm = _roll_z_up(g), _roll_z_down(g)
    Gxpzp, Gxpzm = _roll_z_up(Gxp), _roll_z_down(Gxp)
    Gxmzp, Gxmzm = _roll_z_up(Gxm), _roll_z_down(Gxm)

    Jpp = (Fzp - Fzm) * (Gxp - Gxm) - (Fxp - Fxm) * (Gzp - Gzm)
    Jpx = (
        Gxp * (Fxpzp - Fxpzm) - Gxm * (Fxmzp - Fxmzm)
        - Gzp * (Fxpzp - Fxmzp) + Gzm * (Fxpzm - Fxmzm)
    )
    Jxp = (
        Gxpzp * (Fzp - Fxp) - Gxmzm * (Fxm - Fzm)
        - Gxmzp * (Fzp - Fxm) + Gxpzm * (Fxp - Fzm)
    )

    return (Jpp + Jpx + Jxp) / (12.0 * dx * dz)


def bracket_std(f: jnp.ndarray, g: jnp.ndarray, dx: jnp.ndarray, dz: jnp.ndarray) -> jnp.ndarray:
    """The plain (non-Arakawa) Poisson bracket {f, g}, ported from
    BOUT-dev's ``difops.cxx::bracket()`` *default* case (``BRACKET_STD`` --
    what ``bracket(f, g)`` resolves to when no ``BRACKET_METHOD`` is passed
    at all): ``b0xGrad_dot_Grad(f, g) / Bxy``.

    Found 2026-07-06: ``vorticity.cxx``'s diamagnetic energy_source term
    (``physics/vorticity.py::diamagnetic_energy_source``) calls hermes-3's
    ``bracket(logB, phi)`` with *no* explicit method argument, unlike the
    adjacent ``DivJdia_species`` term which explicitly requests
    ``BRACKET_ARAKAWA`` -- so the two terms use genuinely different
    discretizations.

    ``b0xGrad_dot_Grad(f, g)``, for FCI's g12=g23=0 convention, is
    ``VDDX(vx, g) + VDDZ(vz, g)``, where
    ``vx = g_22*df/dz``, ``vz = -g_22*df/dx`` (both plain *central*
    differences -- ``DDX``/``DDZ``'s default method is ``"C2"``), combined
    with ``g``'s own derivative via ``VDDX(vx, g)``/``VDDZ(vz, g)`` -- and
    *not* via a plain central difference. ``VDDX``/``VDDZ``'s default
    method is ``"U1"``, first-order upwind (``deriv_store.hxx``:
    ``{DERIV::Upwind, "U1"}`` -- confirmed by reading
    ``index_derivs.cxx::VDDX_U1``: ``vc>=0 ? vc*(f.c-f.m) : vc*(f.p-f.c)``,
    a direction-dependent *one-sided* difference, not
    ``vc*0.5*(f.p-f.m)``). An earlier version of this function used a plain
    central difference for this combination -- matched hermes-3 well in the
    deep interior (where truncation error is small regardless of scheme)
    but left a systematic, boundary-localized residual (worse near the
    x-boundaries, where this grid's spacing is coarser -- consistent with
    first-order-vs-second-order truncation error, not a remaining formula
    bug) that a central-vs-upwind cancellation-correlation check ruled out
    as being caused by floating-point noise. Switching to the real upwind
    combination below matches hermes-3's own internal ``bracket(logB,phi)``
    value to ~1e-4 relative at both a deep-interior and a near-boundary
    point (residual consistent with ordinary cross-call floating-point
    noise) -- see PARITY.md's 2026-07-07 entry.

    Since ``vx``/``vz`` are both proportional to the same (always-positive)
    ``g_22``, the upwind branch selection depends only on the *sign* of
    ``df/dz``/``-df/dx`` -- so ``g_22`` still factors out of this function
    exactly as it did under the old central-difference version, and the
    caller's separate ``bracket_factor`` multiplication is unchanged.
    """
    df_dx = (_shift_x_up(f) - _shift_x_down(f)) / (2.0 * dx)
    df_dz = (_roll_z_up(f) - _roll_z_down(f)) / (2.0 * dz)

    g_xp, g_xm = _shift_x_up(g), _shift_x_down(g)
    g_zp, g_zm = _roll_z_up(g), _roll_z_down(g)
    dg_dx_upwind = jnp.where(df_dz >= 0.0, g - g_xm, g_xp - g) / dx
    dg_dz_upwind = jnp.where(df_dx <= 0.0, g - g_zm, g_zp - g) / dz

    return df_dz * dg_dx_upwind - df_dx * dg_dz_upwind
