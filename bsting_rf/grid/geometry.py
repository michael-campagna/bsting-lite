"""Metric tensor and Jacobian, recomputed from primitive grid geometry.

Per the plan, bsting_rf does not trust whatever ``g11``/``g_22``/``J``/etc.
Zoidberg (or an externally-supplied production grid file) happens to write --
production stellarator grids referenced by hermes-3 aren't guaranteed to come
from a generator with the same conventions or accuracy, so this module
rebuilds the metric directly from the per-plane embedding geometry ``R(x, z)``,
``Z(x, z)`` at each fixed ``y``, plus the field-line trace connecting planes.

This module's structure is grounded directly in BOUT++'s own
``Coordinates`` implementation (``src/mesh/coordinates.cxx``,
``src/mesh/parallel/fci.cxx``), Zoidberg's own metric computation
(``zoidberg/grid.py``, ``zoidberg/zoidberg.py``), and the FCI docs
(``manual/sphinx/user_docs/{coordinates,parallel-transforms}.rst``) -- see the
notes below for what's confirmed from that source rather than inferred.

Coordinate conventions: ``x`` is a radial-like flux label, ``z`` is a
binormal/poloidal-like coordinate, both spanning a poloidal (R, Z)
cross-section at fixed ``y``; ``y`` is a toroidal-angle-like *lab-frame*
coordinate -- NOT the field direction. That last point is the whole reason
FCI exists: unlike BOUT++'s standard field-aligned (Clebsch) coordinates,
where ``y`` is constructed to run along B and ``B = (1/J) e_y`` exactly, FCI's
``y`` is a plain coordinate and the field line generally drifts in ``(x, z)``
as ``y`` advances -- which is exactly why ``xt_prime``/``zt_prime``
field-line-tracing data and interpolation are needed at all.

Important subtlety confirmed from ``fci.cxx`` directly: "*the X and Z
coordinates are defined independently on each poloidal plane*" -- each
plane's ``(x, z)`` grid comes from its own, separately-solved elliptic grid.
There is therefore no smooth global chart ``R(x, y, z)`` connecting planes at
fixed ``(x, z)`` -- ``(x, y, z)`` is not an ordinary Riemannian coordinate
system with a single well-defined metric tensor across all of ``y``.
"Poloidal metric" below is a per-plane-only quantity; the actual physical
connection between planes (how a field line drifts in ``(x, z)`` as ``y``
advances) is carried entirely by the field-line trace
(``forward/backward_xt_prime``, ``zt_prime``) and the interpolation it
drives, never by a metric tensor cross term. This matters for what "``g_xy``,
``g_yz`` = 0" means below -- see that note.

Poloidal-plane covariant metric (``g_xx``, ``g_xz``, ``g_zz``) follows
directly and exactly from finite differences of ``R``, ``Z`` with respect to
``x`` and ``z`` at fixed ``y`` -- a standard 2D curvilinear embedding metric,
well-defined *within* one independently-built plane, independent of any
field-line data. This block is what ``Delp2`` (the perpendicular Laplacian,
needed for the vorticity milestone) uses, together with the Christoffel-type
correction terms ``G1``, ``G3`` computed below.

``g_yy`` ("parallel" metric) is a fundamentally different kind of quantity,
confirmed from ``Coordinates::Grad_par``: ``Grad_par(f) = DDY(f) * invSg()``
where ``invSg = 1/sqrt(g_22)``, and for a mesh with parallel slices ``DDY(f)``
is built from ``f.yup()``/``f.ydown()`` -- i.e. the field-line-interpolated
values, not neighbors at fixed ``(x, z)``. So ``sqrt(g_22)`` must be the
physical arc length traveled *along the traced field line* per unit step of
the y-index -- a field-line-tracing-derived quantity, not a coordinate
derivative of ``R, Z`` at fixed ``(x, z)`` (which would describe pure
toroidal motion, a path the field doesn't follow and Grad_par doesn't use).
This module approximates it from the single-hop forward field-line trace
already stored in the grid file (``forward_R``, ``forward_Z``): the
chord+toroidal-arc length between a point and its traced landing point one
y-cell forward, divided by the y step. This is a first-order approximation of
what Zoidberg computes more accurately via sub-stepped arc-length integration
(``refine_parallel_integral``) -- fine for now, revisit if parity checks show
it matters at the resolutions in use. The "toroidal-arc" part of that phrase
is conditional on ``toroidal_y`` (see ``_parallel_covariant_metric``): real
stellarator/tokamak grids need an ``(R*dy)^2`` weighting on the y-step (y is
a genuine toroidal angle), but "straight slab" MMS test grids don't (y is
already a Cartesian length) -- confirmed as a real, non-cosmetic distinction
via a parity mismatch against hermes-3, not assumed.

Cross terms ``g_xy``/``g_yz`` are set to exactly zero here -- but, per the
subtlety above, this is NOT a proven geometric fact (there is no smooth
embedding for a rigorous ``g_xy = e_x . e_y`` to even be evaluated against).
It's a deliberate representational convention shared by both Zoidberg and
BOUT++: checked directly in ``zoidberg/grid.py``'s ``Grid.metric()`` and
``zoidberg/zoidberg.py``'s ``get_metric()``, ``gxy``/``gyz`` are never
computed at all (not defaulted-to-zero, simply absent from the formula) --
only ``gxx, gxz, gzz`` (per-plane, from the poloidal grid) and ``gyy``
(separately, from ``R_major^2 * (|B|/B_y)^2`` when a field model is
available -- the same "arc length per unit y" idea as the ``g_yy``
approximation below, computed analytically from the field instead of by
measuring a traced chord). BOUT++'s side matches: ``coordinates.cxx``
defaults ``g12``/``g23`` to ``0.0`` only because the grid file never supplies
them, not because it derived them to be zero. Real FCI grid files (checked
against hermes-3's ``tests/integrated/fci-example-1/grid.fci.nc``) never
supply ``g12``/``g_12``/``g23``/``g_23`` at all. The physical non-orthogonality
this would otherwise represent (the field line really does drift in
``(x, z)`` as ``y`` advances) isn't lost -- it's fully captured by the
``xt_prime``/``zt_prime`` maps and interpolation instead. The real
consequence: an operator that needed a genuine mixed perpendicular/parallel
term (e.g. a coefficient combining `d/dx` and `d/dy` weighted by ``g_xy``)
could not be represented by this formalism at all -- not "assumed
negligible," but structurally absent. None of hermes-3's FCI physics
components (``Delp2`` for perpendicular, ``Grad_par``/``Div_par`` for
parallel) need such a term, which is why this omission is inconsequential
for the physics scope bsting_rf is porting.

The full 3x3 covariant-tensor-plus-matrix-inverse structure below is not a
simplification either -- it's what BOUT++'s own ``calcCovariant``/
``calcContravariant`` do (a literal dense 3x3 ``invert3x3``, with no FCI
special-casing). With ``g_xy = g_yz = 0`` it's numerically equivalent to
inverting the 2x2 poloidal block and reciprocating ``g_yy`` separately, but
using the same general form BOUT++ uses removes any doubt and costs nothing.

``J`` (Jacobian): BOUT++ computes ``J = 1/sqrt(det(g^ij))`` as a fallback but
prefers the grid file's own ``J`` when present, logging the discrepancy as a
diagnostic (``coordinates.cxx``). Given the block-diagonal structure here,
``J = J_poloidal * sqrt(g_yy)`` where ``J_poloidal = sqrt(g_xx g_zz - g_xz^2)``
-- this module always self-computes ``J`` this way (per the plan's "don't
trust the file" stance); ``tests/unit/test_gridfile_real_fixture.py`` cross-
checks it against a real file's own ``J`` as a diagnostic, matching BOUT++'s
own practice of comparing rather than blindly substituting.

``Bxy`` (field magnitude) is always read directly from the grid file, never
derived -- confirmed as BOUT++'s own priority too (``coordinates.cxx`` prefers
the file's ``Bxy``, only falling back to ``sqrt(g_22)/J`` when it's absent).
This is a genuine physical field-model quantity, not a coordinate-embedding
quantity like the metric/Jacobian, so it doesn't fit the "recompute, don't
trust" treatment the way ``J`` does -- reproducing it independently would mean
re-implementing Zoidberg's magnetic field evaluation, which is out of scope.

Everything here runs once at grid-load time (plain NumPy), not inside any
jitted per-step code path.

``build_geometry`` returns raw (SI-unit) geometry -- R, Z (and hence the
metric derived from them) are in meters, straight from the grid file.
hermes-3 instead works internally in quantities normalized by a reference
length ``rho_s0`` (and field by ``Bnorm``) -- confirmed exactly from
hermes-3.cxx's FCI normalization block: covariant metric components divided
by ``rho_s0^2``, contravariant multiplied by ``rho_s0^2``, ``J`` divided by
``rho_s0^3``, ``Bxy`` divided by ``Bnorm``. Comparing bsting_rf's raw
geometry against hermes-3's own (normalized) dumped fields without
accounting for this looks like a huge discrepancy (a factor of
``1/rho_s0^2`` for the metric) that has nothing to do with the metric
*formula* being wrong -- confirmed by matching that exact ratio numerically
against a real hermes-3 run. ``normalize_geometry`` applies the same
rescaling so comparisons (and eventually the physics components, which need
to operate in hermes-3's unit convention) are apples-to-apples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bsting_rf.config.normalization import Normalization
from bsting_rf.grid.gridfile import RawGrid


def _central_diff_x(f: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """d f / d x via central differences, assuming locally-uniform dx.

    One-sided (first-order) at the radial boundary.
    """
    out = np.empty_like(f)
    out[1:-1] = (f[2:] - f[:-2]) / (2.0 * dx[1:-1])
    out[0] = (f[1] - f[0]) / dx[0]
    out[-1] = (f[-1] - f[-2]) / dx[-1]
    return out


def _central_diff_z(f: np.ndarray, dz: np.ndarray) -> np.ndarray:
    """d f / d z via central differences, periodic in z."""
    f_plus = np.roll(f, -1, axis=2)
    f_minus = np.roll(f, 1, axis=2)
    return (f_plus - f_minus) / (2.0 * dz)


@dataclass(frozen=True)
class Geometry:
    nx: int
    ny: int
    nz: int
    mxg: int
    myg: int

    # Covariant metric tensor components g_{ij}
    g_11: np.ndarray
    g_22: np.ndarray
    g_33: np.ndarray
    g_12: np.ndarray
    g_13: np.ndarray
    g_23: np.ndarray

    # Contravariant metric tensor components g^{ij}
    g11: np.ndarray
    g22: np.ndarray
    g33: np.ndarray
    g12: np.ndarray
    g13: np.ndarray
    g23: np.ndarray

    J: np.ndarray  # Jacobian, sqrt(det(g_{ij}))
    Bxy: np.ndarray  # magnetic field magnitude, read from file (see gridfile.py)

    # Christoffel-type correction terms needed by Delp2 (perpendicular
    # Laplacian): G1 = (d_x(J g11) + d_y(J g12) + d_z(J g13)) / J, and
    # similarly for G3, per coordinates.cxx. The d_y(J g12)/d_y(J g23) terms
    # vanish exactly since g12 = g23 = 0 for FCI, so these reduce to pure
    # fixed-y (poloidal-plane) derivatives -- no field-line data needed.
    G1: np.ndarray
    G3: np.ndarray

    # Poloidal-plane-only Jacobian, sqrt(g_11 g_33 - g_13^2) -- confirmed
    # from hermes-3.cxx (J_perp = sqrt(coord->g_11 * coord->g_33 -
    # coord->g_13^2)), used by the finite-volume operators
    # (operators/finite_volume.py) for cell-face areas. J = J_perp *
    # sqrt(g_22) exactly for this block-diagonal metric.
    J_perp: np.ndarray

    dx: np.ndarray
    dy: np.ndarray
    dz: np.ndarray


def _poloidal_covariant_metric(grid: RawGrid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dR_dx = _central_diff_x(grid.R, grid.dx)
    dZ_dx = _central_diff_x(grid.Z, grid.dx)
    dR_dz = _central_diff_z(grid.R, grid.dz)
    dZ_dz = _central_diff_z(grid.Z, grid.dz)

    g_xx = dR_dx**2 + dZ_dx**2
    g_xz = dR_dx * dR_dz + dZ_dx * dZ_dz
    g_zz = dR_dz**2 + dZ_dz**2
    return g_xx, g_xz, g_zz


def _parallel_covariant_metric(grid: RawGrid, toroidal_y: bool) -> np.ndarray:
    """g_yy via the single-hop forward field-line trace (see module docstring).

    ``toroidal_y`` controls whether the y-displacement contributes an
    ``(R*dy)^2`` term (y is a toroidal angle -- real stellarator/tokamak
    grids) or plain ``dy^2`` (y is already a Cartesian length -- "straight
    slab" test grids). This is NOT recoverable from R/Z data alone: it's a
    property of the grid generator's field model (Zoidberg's own
    ``get_metric()`` only applies R-weighting "if Rmaj is not None", i.e. if
    a genuine cylindrical field model was used), invisible in the primitives
    this module reads. Confirmed as a real, non-cosmetic distinction by
    debugging a parity mismatch against a real hermes-3 run on
    ``MMS_straight_slab_*.fci.grid.nc``: that grid's R is a near-constant
    (1.44-1.56) label with dR=dZ=0 between forward/backward points -- not a
    genuine major radius -- and hermes-3's own g_22 there is exactly 1 (SI),
    not R^2. Real stellarator grids (fci-example-1, W7-X) need
    ``toroidal_y=True`` (the default); straight-slab MMS test grids need
    ``toroidal_y=False``.
    """
    dR = grid.forward_R - grid.R
    dZ = grid.forward_Z - grid.Z
    if toroidal_y:
        R_avg = 0.5 * (grid.R + grid.forward_R)
        y_term_sq = (R_avg * grid.dy) ** 2
    else:
        y_term_sq = grid.dy**2
    arc_length_sq = dR**2 + dZ**2 + y_term_sq
    return arc_length_sq / grid.dy**2


def _invert_metric(g_cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Given g_{ij} stacked as (..., 3, 3), return (g^{ij}, sqrt(det g_{ij}))."""
    det = np.linalg.det(g_cov)
    jacobian = np.sqrt(np.abs(det))
    g_contra = np.linalg.inv(g_cov)
    return g_contra, jacobian


def _christoffel_G1_G3(
    J: np.ndarray, g11: np.ndarray, g13: np.ndarray, g33: np.ndarray, dx: np.ndarray, dz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """G1, G3 per coordinates.cxx, with the g12/g23 (hence d_y) terms dropped
    since they're exactly zero for FCI -- see module docstring."""
    G1 = (_central_diff_x(J * g11, dx) + _central_diff_z(J * g13, dz)) / J
    G3 = (_central_diff_x(J * g13, dx) + _central_diff_z(J * g33, dz)) / J
    return G1, G3


def build_geometry(grid: RawGrid, toroidal_y: bool = True) -> Geometry:
    g_xx, g_xz, g_zz = _poloidal_covariant_metric(grid)
    g_yy = _parallel_covariant_metric(grid, toroidal_y)
    g_xy = np.zeros_like(g_xx)
    g_yz = np.zeros_like(g_xx)

    # Assemble g_{ij} as (nx, ny, nz, 3, 3) for a batched per-point inverse.
    shape = g_xx.shape
    g_cov = np.zeros(shape + (3, 3))
    g_cov[..., 0, 0] = g_xx
    g_cov[..., 1, 1] = g_yy
    g_cov[..., 2, 2] = g_zz
    g_cov[..., 0, 2] = g_cov[..., 2, 0] = g_xz
    g_cov[..., 0, 1] = g_cov[..., 1, 0] = g_xy
    g_cov[..., 1, 2] = g_cov[..., 2, 1] = g_yz

    g_contra, jacobian = _invert_metric(g_cov)
    g11, g13, g33 = g_contra[..., 0, 0], g_contra[..., 0, 2], g_contra[..., 2, 2]
    G1, G3 = _christoffel_G1_G3(jacobian, g11, g13, g33, grid.dx, grid.dz)
    J_perp = np.sqrt(g_xx * g_zz - g_xz**2)

    return Geometry(
        nx=grid.nx,
        ny=grid.ny,
        nz=grid.nz,
        mxg=grid.mxg,
        myg=grid.myg,
        g_11=g_xx,
        g_22=g_yy,
        g_33=g_zz,
        g_12=g_xy,
        g_13=g_xz,
        g_23=g_yz,
        g11=g11,
        g22=g_contra[..., 1, 1],
        g33=g33,
        g12=g_contra[..., 0, 1],
        g13=g13,
        g23=g_contra[..., 1, 2],
        J=jacobian,
        Bxy=grid.Bxy,
        G1=G1,
        G3=G3,
        J_perp=J_perp,
        dx=grid.dx,
        dy=grid.dy,
        dz=grid.dz,
    )


def normalize_geometry(geometry: Geometry, normalization: Normalization) -> Geometry:
    """Rescale a raw (SI-unit) Geometry into hermes-3's rho_s0/Bnorm-normalized
    units -- see module docstring. dx/dy/dz are left untouched (already
    dimensionless index spacings, per hermes-3.cxx's own comment: "dx,dy and
    dz are dimensionless, so J has SI units of volume"). G1/G3 are also left
    unnormalized for now -- not exercised until Delp2/vorticity is ported;
    their correct scaling will be derived and validated at that point rather
    than guessed here.
    """
    import dataclasses

    rho_s0 = normalization.rho_s0
    return dataclasses.replace(
        geometry,
        g_11=geometry.g_11 / rho_s0**2,
        g_22=geometry.g_22 / rho_s0**2,
        g_33=geometry.g_33 / rho_s0**2,
        g_12=geometry.g_12 / rho_s0**2,
        g_13=geometry.g_13 / rho_s0**2,
        g_23=geometry.g_23 / rho_s0**2,
        g11=geometry.g11 * rho_s0**2,
        g22=geometry.g22 * rho_s0**2,
        g33=geometry.g33 * rho_s0**2,
        g12=geometry.g12 * rho_s0**2,
        g13=geometry.g13 * rho_s0**2,
        g23=geometry.g23 * rho_s0**2,
        J=geometry.J / rho_s0**3,
        J_perp=geometry.J_perp / rho_s0**2,
        Bxy=geometry.Bxy / normalization.Bnorm,
    )
