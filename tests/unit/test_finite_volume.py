"""Analytic parity checks for operators/finite_volume.py (div_par_mod),
using the identity field-line map (no poloidal drift) so yup/ydown reduce to
exact plain y-shifts and the finite-volume geometry can be hand-computed.
"""

import numpy as np

from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry
from bsting_lite.operators.finite_volume import build_fv_geometry, div_par_mod
from bsting_lite.grid.gridfile import RawGrid


def _make_uniform_grid(nx, ny, nz, mxg):
    """Straight slab: R = x, Z = z (independent of y), Bxy = 1 uniform,
    identity field-line map -- no poloidal drift as y advances."""
    x = np.arange(nx).reshape(nx, 1, 1)
    z = np.arange(nz).reshape(1, 1, nz)
    R = np.broadcast_to(x + 5.0, (nx, ny, nz)).astype(float)  # offset so R>0 (avoid axis)
    Z = np.broadcast_to(z, (nx, ny, nz)).astype(float)

    xt_prime = np.broadcast_to(x, (nx, ny, nz)).astype(float)
    zt_prime = np.broadcast_to(z, (nx, ny, nz)).astype(float)

    return RawGrid(
        nx=nx, ny=ny, nz=nz, mxg=mxg, myg=1,
        R=R, Z=Z, dx=np.ones((nx, ny, nz)), dy=np.ones((nx, ny, nz)), dz=np.ones((nx, ny, nz)),
        forward_xt_prime=xt_prime, forward_zt_prime=zt_prime,
        backward_xt_prime=xt_prime, backward_zt_prime=zt_prime,
        forward_R=R, forward_Z=Z, backward_R=R, backward_Z=Z,
        ycoords=np.arange(ny, dtype=float), Bxy=np.ones((nx, ny, nz)),
    )


def test_uniform_flow_has_zero_divergence_in_interior():
    """Constant density and velocity, over a y-independent (uniform) cell
    geometry: no accumulation anywhere, div_par_mod should be exactly zero
    at interior points (flux in one face must equal flux out the other when
    density/velocity/geometry don't vary along y)."""
    nx, ny, nz, mxg = 6, 6, 4, 2
    grid = _make_uniform_grid(nx, ny, nz, mxg)
    geometry = build_geometry(grid)
    transform = build_fci_transform(grid)
    fv_geometry = build_fv_geometry(geometry, transform)

    f = np.full((nx, ny, nz), 2.5)
    v = np.full((nx, ny, nz), 1.3)
    wave_speed = np.zeros((nx, ny, nz))

    result, flow_ylow = div_par_mod(f, v, wave_speed, transform, fv_geometry, dissipative=False)
    result = np.asarray(result)

    interior_x = slice(mxg + 1, nx - mxg - 1)
    interior_y = slice(1, ny - 1)  # away from y-array edges (no yup/ydown plane there)
    np.testing.assert_allclose(result[interior_x, interior_y, :], 0.0, atol=1e-10)


def test_fv_geometry_matches_hand_computed_formula():
    nx, ny, nz, mxg = 6, 4, 4, 2
    grid = _make_uniform_grid(nx, ny, nz, mxg)
    geometry = build_geometry(grid)
    transform = build_fci_transform(grid)
    fv_geometry = build_fv_geometry(geometry, transform)

    expected_cellvolume = geometry.J * geometry.dx * geometry.dy * geometry.dz
    np.testing.assert_allclose(np.asarray(fv_geometry.cellvolume), np.asarray(expected_cellvolume))

    # Bxy = 1 uniform everywhere (including yup/ydown, since Bxy is spatially
    # constant) -> By_cell_yhigh = By_cell_ylow = 1, so cellarea_y{up,down}
    # should reduce to plain J_perp * dx * dz.
    expected_area = geometry.J_perp * geometry.dx * geometry.dz
    interior_x = slice(mxg + 1, nx - mxg - 1)
    interior_y = slice(1, ny - 1)
    np.testing.assert_allclose(
        np.asarray(fv_geometry.cellarea_yup)[interior_x, interior_y, :],
        np.asarray(expected_area)[interior_x, interior_y, :],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        np.asarray(fv_geometry.cellarea_ydown)[interior_x, interior_y, :],
        np.asarray(expected_area)[interior_x, interior_y, :],
        rtol=1e-10,
    )
