"""Analytic-geometry sanity check for grid/geometry.py.

Builds a synthetic axisymmetric (straight, non-rotating) circular-cross-section
"grid" -- R = R0 + r(x) cos(theta(z)), Z = r(x) sin(theta(z)), independent of
y -- where the poloidal-plane metric has a known closed form, and checks
build_geometry's finite-difference computation against it to a tolerance
consistent with second-order truncation error. This is the tier-1 "analytic
parity" check called for by the plan's validation strategy, applied to the
geometry/Jacobian recomputation rather than an operator.
"""

import numpy as np

from bsting_lite.grid.geometry import build_geometry
from bsting_lite.grid.gridfile import RawGrid


def _make_circular_grid(nx=24, ny=6, nz=32, r0=0.2, r1=0.5, R0=1.5) -> RawGrid:
    x = np.arange(nx)
    z = np.arange(nz)
    r = r0 + (r1 - r0) * x / (nx - 1)  # (nx,)
    theta = 2 * np.pi * z / nz  # (nz,)

    r_grid, theta_grid = np.meshgrid(r, theta, indexing="ij")  # (nx, nz)
    R2d = R0 + r_grid * np.cos(theta_grid)
    Z2d = r_grid * np.sin(theta_grid)

    R = np.repeat(R2d[:, None, :], ny, axis=1)  # (nx, ny, nz), no y-dependence
    Z = np.repeat(Z2d[:, None, :], ny, axis=1)

    dx = np.full((nx, ny, nz), (r1 - r0) / (nx - 1))
    dz = np.full((nx, ny, nz), 2 * np.pi / nz)

    Ly = 2 * np.pi  # treat y as a toroidal angle over one full turn
    dy_val = Ly / ny
    dy = np.full((nx, ny, nz), dy_val)

    # Straight/axisymmetric field: the field line at fixed (x, z) doesn't move
    # poloidally between y-planes, so forward_R/forward_Z equal the base R/Z.
    forward_R = R.copy()
    forward_Z = Z.copy()
    backward_R = R.copy()
    backward_Z = Z.copy()

    forward_xt_prime = np.tile(x[:, None, None], (1, ny, nz)).astype(float)
    forward_zt_prime = np.tile(z[None, None, :], (nx, ny, 1)).astype(float)
    backward_xt_prime = forward_xt_prime.copy()
    backward_zt_prime = forward_zt_prime.copy()

    ycoords = np.arange(ny) * dy_val
    Bxy = np.ones((nx, ny, nz))

    return RawGrid(
        nx=nx, ny=ny, nz=nz, mxg=2, myg=1,
        R=R, Z=Z, dx=dx, dy=dy, dz=dz,
        forward_xt_prime=forward_xt_prime, forward_zt_prime=forward_zt_prime,
        backward_xt_prime=backward_xt_prime, backward_zt_prime=backward_zt_prime,
        forward_R=forward_R, forward_Z=forward_Z,
        backward_R=backward_R, backward_Z=backward_Z,
        ycoords=ycoords, Bxy=Bxy,
    )


def test_poloidal_metric_matches_analytic_polar_coords():
    nx, ny, nz = 24, 6, 32
    r0, r1, R0 = 0.2, 0.5, 1.5
    grid = _make_circular_grid(nx, ny, nz, r0, r1, R0)
    geom = build_geometry(grid)

    x = np.arange(nx)
    z = np.arange(nz)
    r = r0 + (r1 - r0) * x / (nx - 1)
    theta = 2 * np.pi * z / nz

    r_grid, theta_grid = np.meshgrid(r, theta, indexing="ij")
    R2d = R0 + r_grid * np.cos(theta_grid)

    # _make_circular_grid sets dx = dr/d(index) and dz = dtheta/d(index)
    # exactly, so the derivative-per-index-step convention used by
    # _central_diff_{x,z} (divide by dx/dz) reduces here to a literal
    # d/dr, d/dtheta -- i.e. x and z are physically realized as r and theta
    # themselves. Analytic covariant metric for R = R0 + r*cos(theta),
    # Z = r*sin(theta) is then the textbook polar-coordinate metric:
    # g_xx = 1, g_zz = r^2, g_xz = 0 (orthogonal).
    g_xx_expected = np.ones((nx, nz))
    g_zz_expected = r_grid**2

    # Interior points only -- boundary uses a lower-order one-sided stencil.
    interior = slice(2, -2)
    g_11 = geom.g_11[interior, 0, :]
    g_33 = geom.g_33[interior, 0, :]
    g_13 = geom.g_13[interior, 0, :]

    # g_11 involves only x-derivatives of functions linear in x (the radial
    # coordinate is set up as exactly linear in index), so the central
    # difference is exact regardless of resolution. g_33/J involve
    # z-derivatives of cos/sin, where a plain 2nd-order central difference at
    # finite nz has O(dz^2) truncation error -- looser tolerance below.
    np.testing.assert_allclose(g_11, g_xx_expected[interior, :], rtol=1e-8)
    np.testing.assert_allclose(g_33, g_zz_expected[interior, :], rtol=2e-2)
    np.testing.assert_allclose(g_13, 0.0, atol=1e-8)

    # g_yy should recover R^2 from the single-hop arc-length formula, since
    # the field line doesn't move poloidally between y-planes (pure toroidal
    # arc length: ds = R * dphi).
    g_22_expected = R2d**2
    np.testing.assert_allclose(geom.g_22[interior, 0, :], g_22_expected[interior, :], rtol=1e-6)

    # Jacobian should match sqrt(g_xx * g_yy * g_zz) for this diagonal metric.
    J_expected = np.sqrt(g_xx_expected * g_22_expected * g_zz_expected)
    np.testing.assert_allclose(geom.J[interior, 0, :], J_expected[interior, :], rtol=2e-2)

    # Contravariant metric should invert the covariant one for a diagonal tensor.
    np.testing.assert_allclose(geom.g11[interior, 0, :], 1.0 / g_xx_expected[interior, :], rtol=1e-8)
    np.testing.assert_allclose(geom.g33[interior, 0, :], 1.0 / g_zz_expected[interior, :], rtol=2e-2)


def test_christoffel_G1_G3_match_analytic_polar_coords():
    """G1 = (d_x(J g11) + d_z(J g13))/J, G3 = (d_x(J g13) + d_z(J g33))/J
    (coordinates.cxx, with the g12/g23 terms dropped since they're zero for
    FCI). For R = R0 + r*cos(theta), Z = r*sin(theta) with x==r, z==theta
    (see test above), J = r*R and g13 = 0, so these reduce to:
        G1 = d_r(r*R) / (r*R) = (R + r*cos(theta)) / (r*R)
        G3 = d_theta(R/r) / (r*R) * r = -sin(theta) / (r*R)
    """
    nx, ny, nz = 24, 6, 32
    r0, r1, R0 = 0.2, 0.5, 1.5
    grid = _make_circular_grid(nx, ny, nz, r0, r1, R0)
    geom = build_geometry(grid)

    x = np.arange(nx)
    z = np.arange(nz)
    r = r0 + (r1 - r0) * x / (nx - 1)
    theta = 2 * np.pi * z / nz
    r_grid, theta_grid = np.meshgrid(r, theta, indexing="ij")
    R2d = R0 + r_grid * np.cos(theta_grid)

    G1_expected = (R2d + r_grid * np.cos(theta_grid)) / (r_grid * R2d)
    G3_expected = -np.sin(theta_grid) / (r_grid * R2d)

    interior = slice(2, -2)
    np.testing.assert_allclose(geom.G1[interior, 0, :], G1_expected[interior, :], rtol=3e-2)
    np.testing.assert_allclose(geom.G3[interior, 0, :], G3_expected[interior, :], atol=3e-2)
