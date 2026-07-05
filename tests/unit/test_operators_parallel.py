"""Direct formula checks for operators/parallel.py against difops.cxx.

grad_par/div_par take plain arrays (already-interpolated yup/ydown values),
so these are pure arithmetic checks -- no grid/FCI machinery needed. The
FCI-interpolation-through-the-operator case is exercised at the physics
level once evolve_density is wired up.
"""

import numpy as np

from bsting_rf.operators.parallel import div_par, grad_par


def test_grad_par_matches_hand_computed_central_difference():
    rng = np.random.default_rng(0)
    shape = (4, 3, 5)
    f_up = rng.standard_normal(shape)
    f_down = rng.standard_normal(shape)
    dy = np.full(shape, 0.1)
    g_22 = np.full(shape, 4.0)  # sqrt(g_22) = 2

    result = np.asarray(grad_par(f_up, f_down, dy, g_22))
    expected = (f_up - f_down) / (2.0 * 0.1 * 2.0)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_grad_par_recovers_known_linear_slope():
    """For f(l) = a*l (l the physical parallel arc length), Grad_par should
    recover 'a' exactly regardless of dy/g_22, since central differences are
    exact for linear functions."""
    shape = (3, 3, 3)
    dy = np.full(shape, 0.25)
    g_22 = np.full(shape, 9.0)  # sqrt(g_22) = 3, so dl = dy*sqrt(g_22) = 0.75
    a = 2.5
    dl = 0.25 * 3.0
    f_up = a * dl
    f_down = -a * dl
    result = np.asarray(grad_par(np.full(shape, f_up), np.full(shape, f_down), dy, g_22))
    np.testing.assert_allclose(result, a, rtol=1e-12)


def test_div_par_reduces_to_grad_par_when_Bxy_uniform():
    """When Bxy is spatially uniform (Bxy = Bxy_up = Bxy_down), div_par(f, v)
    with v held fixed reduces to v * grad_par(f) (Bxy cancels out of the
    ratio, matching Bxy*(f_up*v/Bxy - f_down*v/Bxy)/(2 dy sqrt(g22)) =
    v*(f_up-f_down)/(2 dy sqrt(g22)))."""
    rng = np.random.default_rng(1)
    shape = (4, 3, 5)
    f_up = rng.standard_normal(shape)
    f_down = rng.standard_normal(shape)
    v = 1.7
    dy = np.full(shape, 0.1)
    g_22 = np.full(shape, 4.0)
    Bxy = np.full(shape, 3.0)

    result = np.asarray(
        div_par(f_up, f_down, np.full(shape, v), np.full(shape, v), Bxy, Bxy, Bxy, dy, g_22)
    )
    expected = v * np.asarray(grad_par(f_up, f_down, dy, g_22))
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_div_par_matches_hand_computed_formula_with_nonuniform_Bxy():
    rng = np.random.default_rng(2)
    shape = (4, 3, 5)
    f_up, f_down = rng.standard_normal(shape), rng.standard_normal(shape)
    v_up, v_down = rng.standard_normal(shape), rng.standard_normal(shape)
    Bxy, Bxy_up, Bxy_down = (rng.uniform(0.5, 2.0, shape) for _ in range(3))
    dy = np.full(shape, 0.1)
    g_22 = rng.uniform(1.0, 5.0, shape)

    result = np.asarray(div_par(f_up, f_down, v_up, v_down, Bxy, Bxy_up, Bxy_down, dy, g_22))
    expected = (
        Bxy
        * ((f_up * v_up / Bxy_up) - (f_down * v_down / Bxy_down))
        / (2.0 * dy * np.sqrt(g_22))
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12)
