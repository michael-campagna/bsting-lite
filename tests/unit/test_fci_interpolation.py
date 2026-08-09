"""Parity checks for fci/interpolation.py against BOUT-dev's literal source.

Two independent checks:
1. hermite_taps' separable outer-product weights are compared against a
   line-by-line transcription of hermite_spline_xz.cxx's actual
   ``newWeights[...]`` accumulation (the hand-expanded fast path BOUT++ runs),
   not a re-derivation -- this is the load-bearing check.
2. apply_fci_interp reproduces a quadratic polynomial field exactly at a
   fractional interior point, since central-difference derivatives (which
   BOUT++'s Hermite spline uses in place of analytic ones) are exact for
   polynomials up to degree 2.
"""

import numpy as np

from bsting_lite.fci.interpolation import apply_fci_interp, hermite_basis, hermite_taps


def _literal_new_weights(t_x: float, t_z: float) -> np.ndarray:
    """Direct transcription of hermite_spline_xz.cxx lines ~243-287
    (the newWeights[...] accumulation), returning a (4, 4) array indexed
    [x_offset+1, z_offset+1] for x_offset, z_offset in {-1, 0, 1, 2}.
    """
    h00_x, h01_x, h10_x, h11_x = hermite_basis(np.array(t_x))
    h00_z, h01_z, h10_z, h11_z = hermite_basis(np.array(t_z))
    h00_x, h01_x, h10_x, h11_x = float(h00_x), float(h01_x), float(h10_x), float(h11_x)
    h00_z, h01_z, h10_z, h11_z = float(h00_z), float(h01_z), float(h10_z), float(h11_z)

    # Index by BOUT++'s literal newWeights[0..15], per parallel_slice_field
    # comment: index = (x_offset+1)*4 + (z_offset+1).
    w = np.zeros(16)

    def idx(x_offset, z_offset):
        return (x_offset + 1) * 4 + (z_offset + 1)

    w[idx(0, 0)] += h00_x * h00_z
    w[idx(1, 0)] += h01_x * h00_z
    w[idx(1, 0)] += h10_x * h00_z / 2
    w[idx(-1, 0)] -= h10_x * h00_z / 2
    w[idx(2, 0)] += h11_x * h00_z / 2
    w[idx(0, 0)] -= h11_x * h00_z / 2

    w[idx(0, 1)] += h00_x * h01_z
    w[idx(1, 1)] += h01_x * h01_z
    w[idx(1, 1)] += h10_x * h01_z / 2
    w[idx(-1, 1)] -= h10_x * h01_z / 2
    w[idx(2, 1)] += h11_x * h01_z / 2
    w[idx(0, 1)] -= h11_x * h01_z / 2

    w[idx(0, 1)] += h00_x * h10_z / 2
    w[idx(0, -1)] -= h00_x * h10_z / 2
    w[idx(1, 1)] += h01_x * h10_z / 2
    w[idx(1, -1)] -= h01_x * h10_z / 2
    w[idx(1, 1)] += h10_x * h10_z / 4
    w[idx(1, -1)] -= h10_x * h10_z / 4
    w[idx(-1, 1)] -= h10_x * h10_z / 4
    w[idx(-1, -1)] += h10_x * h10_z / 4
    w[idx(2, 1)] += h11_x * h10_z / 4
    w[idx(2, -1)] -= h11_x * h10_z / 4
    w[idx(0, 1)] -= h11_x * h10_z / 4
    w[idx(0, -1)] += h11_x * h10_z / 4

    w[idx(0, 2)] += h00_x * h11_z / 2
    w[idx(0, 0)] -= h00_x * h11_z / 2
    w[idx(1, 2)] += h01_x * h11_z / 2
    w[idx(1, 0)] -= h01_x * h11_z / 2
    w[idx(1, 2)] += h10_x * h11_z / 4
    w[idx(1, 0)] -= h10_x * h11_z / 4
    w[idx(-1, 2)] -= h10_x * h11_z / 4
    w[idx(-1, 0)] += h10_x * h11_z / 4
    w[idx(2, 2)] += h11_x * h11_z / 4
    w[idx(2, 0)] -= h11_x * h11_z / 4
    w[idx(0, 2)] -= h11_x * h11_z / 4
    w[idx(0, 0)] += h11_x * h11_z / 4

    return w.reshape(4, 4)  # [x_offset+1, z_offset+1]


def test_separable_weights_match_literal_newWeights():
    for t_x, t_z in [(0.0, 0.0), (1.0, 1.0), (0.3, 0.7), (0.85, 0.1), (0.5, 0.5)]:
        literal = _literal_new_weights(t_x, t_z)
        w_x = np.asarray(hermite_taps(np.array(t_x)))
        w_z = np.asarray(hermite_taps(np.array(t_z)))
        separable = np.outer(w_x, w_z)
        np.testing.assert_allclose(separable, literal, atol=1e-13)


def test_apply_fci_interp_reproduces_quadratic_exactly():
    nx, nz = 12, 12
    x = np.arange(nx)
    z = np.arange(nz)
    xx, zz = np.meshgrid(x, z, indexing="ij")

    def poly(x, z):
        return 1.0 + 2.0 * x - 3.0 * z + 0.5 * x**2 + 1.5 * z**2 + 2.0 * x * z

    f = poly(xx, zz).astype(float)[:, None, :]  # (nx, 1, nz)

    i0, k0 = 5, 6
    t_x, t_z = 0.37, 0.62
    w_x = np.asarray(hermite_taps(np.array(t_x)))
    w_z = np.asarray(hermite_taps(np.array(t_z)))
    weights = np.outer(w_x, w_z).reshape(-1)

    offsets = (-1, 0, 1, 2)
    gather_idx = np.array(
        [((i0 + dx) * 1 + 0) * nz + ((k0 + dz) % nz) for dx in offsets for dz in offsets]
    )
    gather_idx = gather_idx.reshape(1, 1, 1, 16)
    weights = weights.reshape(1, 1, 1, 16)

    result = apply_fci_interp(f, gather_idx, weights)
    expected = poly(i0 + t_x, k0 + t_z)
    np.testing.assert_allclose(float(result[0, 0, 0]), expected, rtol=1e-12)
