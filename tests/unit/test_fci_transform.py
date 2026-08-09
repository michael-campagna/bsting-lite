"""Tier-1 analytic parity checks for fci/transform.py (no hermes-3 run
needed) -- the identity field-line map should make yup/ydown exact plain
y-shifts, and boundary detection should trigger exactly where expected.

y_periodic=True is the default (see fci/transform.py's docstring on
_build_map): confirmed against a real hermes-3 run that has_bndry_yup/
has_bndry_ydown are False everywhere a field line stays in the x domain,
even at the y=0/y=ny-1 planes -- Zoidberg grids are always fully periodic
in y by construction (write_maps sets ixseps1=ixseps2=nx+1). The only real
parallel-boundary condition is a field line leaving the domain in x.
"""

import numpy as np

from bsting_lite.fci.transform import build_fci_transform, ydown, yup
from bsting_lite.grid.gridfile import RawGrid


def _make_raw_grid(nx, ny, nz, mxg, forward_xt_prime, forward_zt_prime,
                    backward_xt_prime, backward_zt_prime) -> RawGrid:
    zeros = np.zeros((nx, ny, nz))
    return RawGrid(
        nx=nx, ny=ny, nz=nz, mxg=mxg, myg=1,
        R=zeros, Z=zeros, dx=np.ones((nx, ny, nz)), dy=np.ones((nx, ny, nz)),
        dz=np.ones((nx, ny, nz)),
        forward_xt_prime=forward_xt_prime, forward_zt_prime=forward_zt_prime,
        backward_xt_prime=backward_xt_prime, backward_zt_prime=backward_zt_prime,
        forward_R=zeros, forward_Z=zeros, backward_R=zeros, backward_Z=zeros,
        ycoords=np.arange(ny, dtype=float), Bxy=np.ones((nx, ny, nz)),
    )


def test_identity_map_gives_exact_y_shift_including_periodic_wrap():
    """xt_prime(x,y,z) = x, zt_prime(x,y,z) = z exactly (field line stays at
    the same poloidal position as y advances -- the trivial straight-field
    case) should make yup(f)[x,y,z] == f[x,(y+1)%ny,z] exactly for ALL y,
    including the wrap at the y-array edges (y_periodic=True default)."""
    nx, ny, nz, mxg = 10, 6, 8, 2
    x = np.arange(nx).reshape(nx, 1, 1)
    z = np.arange(nz).reshape(1, 1, nz)
    xt_prime = np.broadcast_to(x, (nx, ny, nz)).astype(float)
    zt_prime = np.broadcast_to(z, (nx, ny, nz)).astype(float)

    grid = _make_raw_grid(nx, ny, nz, mxg, xt_prime, zt_prime, xt_prime, zt_prime)
    transform = build_fci_transform(grid)

    rng = np.random.default_rng(0)
    f = rng.standard_normal((nx, ny, nz))

    f_up = np.asarray(yup(f, transform))
    f_down = np.asarray(ydown(f, transform))

    # Interior x only (away from the radial boundary, where the field line
    # doesn't leave the domain) -- but ALL y, thanks to periodic wrap.
    interior_x = slice(mxg + 1, nx - mxg - 1)
    for y in range(ny):
        np.testing.assert_allclose(
            f_up[interior_x, y, :], f[interior_x, (y + 1) % ny, :], atol=1e-12
        )
        np.testing.assert_allclose(
            f_down[interior_x, y, :], f[interior_x, (y - 1) % ny, :], atol=1e-12
        )


def test_boundary_flagged_when_field_line_leaves_domain_in_x():
    nx, ny, nz, mxg = 10, 4, 8, 2
    # Field line drifts radially outward by 1 full cell per y-step -- should
    # leave the domain (x >= xend) for points near the outer edge.
    x = np.arange(nx).reshape(nx, 1, 1)
    z = np.arange(nz).reshape(1, 1, nz)
    xt_prime = np.broadcast_to(x + 1, (nx, ny, nz)).astype(float)
    zt_prime = np.broadcast_to(z, (nx, ny, nz)).astype(float)

    grid = _make_raw_grid(nx, ny, nz, mxg, xt_prime, zt_prime, xt_prime, zt_prime)
    transform = build_fci_transform(grid)

    xstart, xend = mxg, nx - mxg  # exclusive upper bound
    is_boundary = np.asarray(transform.forward.is_boundary)
    # Points whose landing x-index (x+1) is >= xend must be flagged, at
    # every y-plane (no special-casing of the y edges under periodic y).
    interior_x = slice(xstart, xend)
    expected = (x + 1 >= xend)
    expected = np.broadcast_to(expected, (nx, ny, nz))[interior_x]
    np.testing.assert_array_equal(is_boundary[interior_x], expected)


def test_no_boundary_flagged_anywhere_for_identity_map_with_periodic_y():
    """Matches the real hermes-3 observation: has_bndry_yup/ydown are False
    everywhere for a field line that never leaves the x domain."""
    nx, ny, nz, mxg = 10, 4, 8, 2
    x = np.arange(nx).reshape(nx, 1, 1)
    z = np.arange(nz).reshape(1, 1, nz)
    xt_prime = np.broadcast_to(x, (nx, ny, nz)).astype(float)
    zt_prime = np.broadcast_to(z, (nx, ny, nz)).astype(float)

    grid = _make_raw_grid(nx, ny, nz, mxg, xt_prime, zt_prime, xt_prime, zt_prime)
    transform = build_fci_transform(grid)

    interior_x = slice(mxg, nx - mxg)
    assert not np.any(np.asarray(transform.forward.is_boundary)[interior_x])
    assert not np.any(np.asarray(transform.backward.is_boundary)[interior_x])


def test_non_periodic_y_option_still_flags_array_edges():
    """The y_periodic=False option (not currently used by any validated
    case, but kept available) should reproduce the old hard-edge behavior."""
    nx, ny, nz, mxg = 10, 4, 8, 2
    x = np.arange(nx).reshape(nx, 1, 1)
    z = np.arange(nz).reshape(1, 1, nz)
    xt_prime = np.broadcast_to(x, (nx, ny, nz)).astype(float)
    zt_prime = np.broadcast_to(z, (nx, ny, nz)).astype(float)

    grid = _make_raw_grid(nx, ny, nz, mxg, xt_prime, zt_prime, xt_prime, zt_prime)
    transform = build_fci_transform(grid, y_periodic=False)

    interior_x = slice(mxg, nx - mxg)
    fwd_boundary = np.asarray(transform.forward.is_boundary)[interior_x]
    bwd_boundary = np.asarray(transform.backward.is_boundary)[interior_x]
    assert np.all(fwd_boundary[:, ny - 1, :])
    assert not np.any(fwd_boundary[:, : ny - 1, :])
    assert np.all(bwd_boundary[:, 0, :])
    assert not np.any(bwd_boundary[:, 1:, :])
