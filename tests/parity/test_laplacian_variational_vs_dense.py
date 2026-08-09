"""Task #55/#56: validates the new energy-functional/matrix-free-CG
Laplacian solve (``operators/laplacian.py::solve_laplacian_variational``,
``physics/vorticity.py::solve_phi(..., method="variational")``) against
this project's own EXISTING, hermes-3-matching dense-factorization solve
(``method="dense"``) -- NOT against raw hermes-3 dumps directly, per the
user's own framing: "validate it against what we've got -- it should
agree, just not to machine precision".

Both methods solve the same continuum equation (``Div_perp(C*Grad_perp(x))
= Vort`` -- see operators/laplacian.py's module docstring for the
derivation), but via genuinely different discretizations: "dense" is the
BOUT-dev-ported, non-symmetric-by-construction stencil that matches real
hermes-3 numbers; "variational" is a symmetric-by-construction stencil
built from differentiating a discrete energy functional.

**History (2026-07-11)**: this test originally measured ~48%/~7.9%
disagreement on the two grids below and documented that as a "genuine,
converging discretization-difference floor, not a bug." A user challenge
("their mutual disagreement should be bounded by the sum of each method's
own discretization error against the true solution -- a multi-percent gap
is implausible for two convergent, consistent discretizations") prompted
a rigorous re-derivation, using method-of-manufactured-solutions
convergence studies and numerical stencil probing (see
``tests/validation_runs/vorticity_methods_trajectory_comparison/
mms_convergence_study*.py`` and ``probe_energy_functional_stencil.py``),
that found FOUR real, structural bugs in ``energy_functional`` (see its
own docstring in ``operators/laplacian.py`` for each one's full detail):

1. ``g33``'s energy term squared an x-averaged z-derivative, introducing
   spurious diagonal coupling with no physical basis.
2. The Dirichlet boundary condition was placed a half-cell off from
   ``apply_laplacian``'s own validated ghost-point convention.
3. The cross (``g13``) term multiplied two derivative estimates centered
   at different z-locations (a z-face vs a z-cell-center) -- invisible
   for constant coefficients (the offset cancels under periodic
   summation) but a real bias once coefficients vary in z.
4. The ``g33`` term's own coefficient (``g33``/``C``/``J``) was read at
   the z-cell-center instead of the z-face where its paired derivative
   estimate (``dphidz_here``) actually lives -- the same pattern as bug
   3, in a different term.

Fixing all four restored EXACT (machine-precision) agreement on flat/
constant-coefficient grids and reduced the curved-grid gap from ~7.9% to
~0.94%. Extensive further investigation (symbolic MMS tests with
amplitudes matched to the real curved grid's actual measured coefficient
variation, plus an assumption-free real-data self-convergence/Richardson
study) confirmed the residual ~0.94% is a legitimate, resolution-limited
truncation-difference floor -- not a further bug -- since every
isolatable mechanism now converges cleanly at the expected 2nd order, and
the real grid's own self-convergence rate climbs smoothly toward 2.0
(0.48 -> 1.53 across two halvings) rather than showing the flat/negative/
erratic signature a remaining bug would produce.

Actually measured (2026-07-11, post-fix) on this test's own two grids:

- vorticity_ny16's flat MMS grid (8x32x4, 4 free x-points, uniform
  coefficients): **7.0e-12** relative disagreement -- solver-tolerance
  noise, not a discretization difference at all.
- vorticity_curved's real curved W7-X grid (36x8x128, 32 free x-points,
  strongly spatially-varying g11/g33/g13/J/C): **0.939%** relative
  disagreement -- the legitimate resolution-limited floor above.

Tolerances below are set from these actually-measured values, with
margin generous enough to absorb ordinary solver-tolerance/snapshot
variation but tight enough to catch a regression of any of the four bugs
above.

**2026-07-12**: the residual ~0.94% floor was then shown (PARITY.md's
2026-07-12 entries) to be inherent to `energy_functional`'s own
face-averaged discretization -- two further, rigorously-tested attempts
to close it (harmonic-mean and higher-order face reconstruction) both
failed on real grids, because `dense`'s own operator is provably
non-symmetric and no energy-functional-based method (always symmetric by
construction) can exactly reproduce it. This led to a structurally
different method, ``"dense_preconditioned"``: solves `dense`'s own
equation exactly via matrix-free GMRES, preconditioned by Chebyshev
semi-iteration on `energy_functional`'s cheap SPD structure instead of
the large per-plane factorization -- confirmed to match `dense` to
~9e-5 relative on the real curved grid (see
``test_dense_preconditioned_matches_dense_on_curved_grid`` below), three
to four orders of magnitude tighter than the energy-functional family's
own gap.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from bsting_lite.config.normalization import Normalization
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.laplacian import (
    build_chebyshev_preconditioner,
    build_multigrid_preconditioner,
    compute_laplacian_eigenvalue_bounds,
    factorize_laplacian_variational_banded,
    solve_laplacian_variational,
    solve_laplacian_variational_chebyshev,
)
from bsting_lite.physics.vorticity import pi_hat, solve_phi

AA_H, Z_H = 1.0, 1.0
AA_E, Z_E = 1.0 / 1836.0, -1.0


def _load_phi_inputs(dmp_file):
    Vort = get_field(dmp_file, "Vort", t_index=1)
    Ph = get_field(dmp_file, "Ph+", t_index=1)
    Pe = get_field(dmp_file, "Pe", t_index=1)
    pih = pi_hat([(Ph, Z_H, AA_H), (Pe, Z_E, AA_E)], 1.0)
    return Vort, pih


def _check_agreement(grid_file, dmp_file, toroidal_y, normalization, rel_tol):
    if not dmp_file.exists():
        pytest.skip(f"validation run not present: {dmp_file}")

    raw_grid = load_raw_grid(grid_file)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=toroidal_y), normalization)
    Vort, pih = _load_phi_inputs(dmp_file)

    phi_dense = np.asarray(solve_phi(Vort, pih, geometry, 1.0, method="dense"))
    phi_var = np.asarray(
        solve_phi(Vort, pih, geometry, 1.0, method="variational", tol=1e-10, atol=1e-14)
    )
    assert not np.any(np.isnan(phi_var)), "variational solve produced NaN"

    mxg, nx = raw_grid.mxg, raw_grid.nx
    interior_x = slice(mxg, nx - mxg)
    phi_dense_i = phi_dense[interior_x]
    phi_var_i = phi_var[interior_x]

    max_abs_diff = np.max(np.abs(phi_var_i - phi_dense_i))
    max_abs_dense = np.max(np.abs(phi_dense_i))
    rel_diff = max_abs_diff / max_abs_dense
    assert rel_diff < rel_tol, (
        f"variational vs dense: max relative diff {rel_diff:.3%} (tolerance {rel_tol:.0%})"
    )


def test_variational_agrees_with_dense_on_flat_grid():
    """vorticity_ny16's flat MMS grid -- uniform coefficients, so the two
    discretizations agree to near machine/solver-tolerance precision
    post-bug-fix (measured 7.0e-12; see module docstring). ``1e-6`` leaves
    ~4 orders of margin for ordinary CG/GMRES tolerance variation while
    still catching a regression of any of the four fixed bugs, each of
    which produced a multi-percent-or-larger gap on this exact grid."""
    RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "vorticity_ny16"
    NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)
    _check_agreement(
        RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc",
        RUN_DIR / "data" / "BOUT.dmp.0.nc",
        toroidal_y=False,
        normalization=NORMALIZATION,
        rel_tol=1e-6,
    )


def test_variational_agrees_with_dense_on_curved_grid():
    """vorticity_curved's real curved W7-X grid -- strongly spatially-
    varying coefficients, so a real (measured 0.939%, post-bug-fix)
    resolution-limited discretization-difference floor remains (see
    module docstring for why this is understood to be legitimate, not a
    bug). ``2%`` gives ~2x margin over the measured value."""
    RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "vorticity_curved"
    NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
    _check_agreement(
        RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc",
        RUN_DIR / "data" / "BOUT.dmp.0.nc",
        toroidal_y=True,
        normalization=NORMALIZATION,
        rel_tol=0.02,
    )


def _check_banded_matches_variational_cg(grid_file, dmp_file, toroidal_y, normalization):
    """``"banded"`` (task #59) solves the *exact same* discretization as
    ``"variational"`` (same energy functional, same discrete operator) --
    just via a precomputed banded Cholesky factorization instead of CG --
    so unlike the dense-vs-variational comparisons above, this should
    agree near machine precision (confirmed directly: ~1e-11 to ~1e-14
    relative on the grids below), not just "a few significant digits"."""
    if not dmp_file.exists():
        pytest.skip(f"validation run not present: {dmp_file}")

    raw_grid = load_raw_grid(grid_file)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=toroidal_y), normalization)
    Vort, pih = _load_phi_inputs(dmp_file)

    phi_var = np.asarray(
        solve_phi(Vort, pih, geometry, 1.0, method="variational", tol=1e-10, atol=1e-14)
    )
    C = 1.0 / geometry.Bxy**2
    factorization = factorize_laplacian_variational_banded(C, geometry)
    phi_banded = np.asarray(
        solve_phi(Vort, pih, geometry, 1.0, method="banded", banded_factorization=factorization)
    )
    assert not np.any(np.isnan(phi_banded)), "banded solve produced NaN"

    mxg, nx = raw_grid.mxg, raw_grid.nx
    interior_x = slice(mxg, nx - mxg)
    max_abs_diff = np.max(np.abs(phi_banded[interior_x] - phi_var[interior_x]))
    max_abs_var = np.max(np.abs(phi_var[interior_x]))
    rel_diff = max_abs_diff / max_abs_var
    assert rel_diff < 1e-8, f"banded vs variational: max relative diff {rel_diff:.3e} (tolerance 1e-8)"


def test_banded_matches_variational_on_flat_grid():
    RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "vorticity_ny16"
    NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)
    _check_banded_matches_variational_cg(
        RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc",
        RUN_DIR / "data" / "BOUT.dmp.0.nc",
        toroidal_y=False,
        normalization=NORMALIZATION,
    )


def test_banded_matches_variational_on_curved_grid():
    RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "vorticity_curved"
    NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
    _check_banded_matches_variational_cg(
        RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc",
        RUN_DIR / "data" / "BOUT.dmp.0.nc",
        toroidal_y=True,
        normalization=NORMALIZATION,
    )


def test_multigrid_preconditioner_matches_jacobi_on_flat_grid():
    """``build_multigrid_preconditioner`` (task #60) as CG's ``M`` should
    converge to the same answer as plain Jacobi preconditioning -- only
    checked on the small flat grid here (fast); the curved grid is
    validated in PARITY.md's task #60 entry instead (a full multigrid
    solve there takes tens of seconds -- too slow for the routine
    regression suite, see that entry for why: the coarsest-level solve's
    jax.lax.scan-based triangular substitution doesn't parallelize well
    on GPU)."""
    RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "vorticity_ny16"
    GRID_FILE = RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
    DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"
    if not DMP_FILE.exists():
        pytest.skip(f"validation run not present: {DMP_FILE}")
    NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    Vort, _ = _load_phi_inputs(DMP_FILE)
    Vort_j = jnp.asarray(Vort)
    C = 1.0 / geometry.Bxy**2

    phi_jacobi = solve_laplacian_variational(Vort_j, C, geometry, tol=1e-8, atol=1e-12)
    M = build_multigrid_preconditioner(C, geometry, Vort_j.shape, max_level=1, n_smooth=2)
    phi_mg = solve_laplacian_variational(
        Vort_j, C, geometry, tol=1e-8, atol=1e-12, precondition=False, preconditioner=M,
    )
    assert not np.any(np.isnan(np.asarray(phi_mg))), "multigrid-preconditioned solve produced NaN"

    mxg, nx = raw_grid.mxg, raw_grid.nx
    interior_x = slice(mxg, nx - mxg)
    diff = np.abs(np.asarray(phi_mg)[interior_x] - np.asarray(phi_jacobi)[interior_x])
    rel_diff = diff.max() / np.max(np.abs(np.asarray(phi_jacobi)[interior_x]))
    assert rel_diff < 1e-3, f"multigrid vs Jacobi: max relative diff {rel_diff:.3e} (tolerance 1e-3)"


def test_chebyshev_preconditioner_matches_jacobi_on_flat_grid():
    """``build_chebyshev_preconditioner`` (task #62) -- only checked on
    the small flat grid here (fast); the curved grid is validated in
    PARITY.md's task #62 entry instead (its one-time exact-eigenvalue-
    bounds setup, via jnp.linalg.eigvalsh per plane, takes ~48s there --
    too slow for the routine regression suite, though still much faster
    than banded/multigrid's own setup+solve cost combined)."""
    RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "vorticity_ny16"
    GRID_FILE = RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
    DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"
    if not DMP_FILE.exists():
        pytest.skip(f"validation run not present: {DMP_FILE}")
    NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    Vort, _ = _load_phi_inputs(DMP_FILE)
    Vort_j = jnp.asarray(Vort)
    C = 1.0 / geometry.Bxy**2

    phi_jacobi = solve_laplacian_variational(Vort_j, C, geometry, tol=1e-8, atol=1e-12)
    M = build_chebyshev_preconditioner(C, geometry, Vort_j.shape, degree=10)
    phi_cheb = solve_laplacian_variational(
        Vort_j, C, geometry, tol=1e-8, atol=1e-12, precondition=False, preconditioner=M,
    )
    assert not np.any(np.isnan(np.asarray(phi_cheb))), "chebyshev-preconditioned solve produced NaN"

    mxg, nx = raw_grid.mxg, raw_grid.nx
    interior_x = slice(mxg, nx - mxg)
    diff = np.abs(np.asarray(phi_cheb)[interior_x] - np.asarray(phi_jacobi)[interior_x])
    rel_diff = diff.max() / np.max(np.abs(np.asarray(phi_jacobi)[interior_x]))
    assert rel_diff < 1e-6, f"chebyshev vs Jacobi: max relative diff {rel_diff:.3e} (tolerance 1e-6)"


def test_standalone_chebyshev_solver_matches_jacobi_on_flat_grid():
    """``solve_laplacian_variational_chebyshev`` (task #65) -- the CG-free
    Chebyshev semi-iterative solve, used directly rather than nested inside
    CG as a preconditioner (contrast the previous test). Only checked on
    the small flat grid here for the same reason as the preconditioner
    test above (curved grid's eigenvalue-bounds setup is ~48s, too slow
    for the routine suite; benchmarked separately in
    ``bsting_lite/cluster/bench_standalone_chebyshev.py``, see PARITY.md's
    task #65 entry)."""
    RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "vorticity_ny16"
    GRID_FILE = RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
    DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"
    if not DMP_FILE.exists():
        pytest.skip(f"validation run not present: {DMP_FILE}")
    NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    Vort, _ = _load_phi_inputs(DMP_FILE)
    Vort_j = jnp.asarray(Vort)
    C = 1.0 / geometry.Bxy**2

    phi_jacobi = solve_laplacian_variational(Vort_j, C, geometry, tol=1e-8, atol=1e-12)

    lambda_min, lambda_max = compute_laplacian_eigenvalue_bounds(C, geometry, Vort_j.shape)
    phi_standalone = solve_laplacian_variational_chebyshev(
        Vort_j, C, geometry, degree=200, lambda_min=lambda_min, lambda_max=lambda_max,
    )
    assert not np.any(np.isnan(np.asarray(phi_standalone))), "standalone chebyshev solve produced NaN"

    mxg, nx = raw_grid.mxg, raw_grid.nx
    interior_x = slice(mxg, nx - mxg)
    diff = np.abs(np.asarray(phi_standalone)[interior_x] - np.asarray(phi_jacobi)[interior_x])
    rel_diff = diff.max() / np.max(np.abs(np.asarray(phi_jacobi)[interior_x]))
    assert rel_diff < 1e-6, (
        f"standalone chebyshev vs Jacobi: max relative diff {rel_diff:.3e} (tolerance 1e-6)"
    )


def test_solve_phi_chebyshev_cg_matches_dense_on_flat_grid():
    """``solve_phi(method="chebyshev_cg")`` (task #62's preconditioner,
    wired to a real ``method=`` dispatch string in task #83) -- checks the
    *wiring* (``chebyshev_cg_preconditioner`` threaded through ``solve_phi``
    end to end, same call path ``physics/rhs.py::build_rhs`` uses), not the
    preconditioner's own numerics (already covered by
    ``test_chebyshev_preconditioner_matches_jacobi_on_flat_grid`` above).
    Compared against ``"dense"`` (not Jacobi-CG) since that's the real
    reference every other method in this project is validated against."""
    RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "vorticity_ny16"
    GRID_FILE = RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
    DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"
    if not DMP_FILE.exists():
        pytest.skip(f"validation run not present: {DMP_FILE}")
    NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    Vort, pih = _load_phi_inputs(DMP_FILE)

    phi_dense = solve_phi(Vort, pih, geometry, 1.0, method="dense")

    C = 1.0 / geometry.Bxy**2
    M = build_chebyshev_preconditioner(C, geometry, jnp.asarray(Vort).shape, degree=10)
    phi_cheb_cg = solve_phi(
        Vort, pih, geometry, 1.0, method="chebyshev_cg", chebyshev_cg_preconditioner=M,
        tol=1e-8, atol=1e-12,
    )
    assert not np.any(np.isnan(np.asarray(phi_cheb_cg))), "chebyshev_cg solve_phi produced NaN"

    mxg, nx = raw_grid.mxg, raw_grid.nx
    interior_x = slice(mxg, nx - mxg)
    diff = np.abs(np.asarray(phi_cheb_cg)[interior_x] - np.asarray(phi_dense)[interior_x])
    rel_diff = diff.max() / np.max(np.abs(np.asarray(phi_dense)[interior_x]))
    # Same discretization as "variational" (energy-functional CG), so the
    # same near-machine-precision flat-grid dense-vs-variational agreement
    # documented at the top of this file applies here too, post-bug-fix.
    assert rel_diff < 1e-6, f"chebyshev_cg vs dense: max relative diff {rel_diff:.3e} (tolerance 1e-6)"


def _check_dense_preconditioned_matches_dense(grid_file, dmp_file, toroidal_y, normalization):
    """``"dense_preconditioned"`` (2026-07-12) solves *the same equation*
    as ``"dense"`` -- matrix-free GMRES on ``apply_laplacian``, exactly
    like the no-``factorization`` ``"dense"`` fallback -- just
    preconditioned by Chebyshev semi-iteration on ``energy_functional``'s
    cheap SPD structure instead of plain Jacobi. Since there's no
    discretization difference at all (unlike every other alternative
    method in this file), agreement should be far tighter than any of
    those -- limited only by ordinary GMRES solver tolerance, not a
    truncation-error floor (confirmed directly: ~9e-5 relative on the
    real curved grid, see ``diag_gmres_variational_preconditioner.py``)."""
    if not dmp_file.exists():
        pytest.skip(f"validation run not present: {dmp_file}")

    raw_grid = load_raw_grid(grid_file)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=toroidal_y), normalization)
    Vort, pih = _load_phi_inputs(dmp_file)

    phi_dense = np.asarray(solve_phi(Vort, pih, geometry, 1.0, method="dense"))
    phi_precond = np.asarray(
        solve_phi(Vort, pih, geometry, 1.0, method="dense_preconditioned", tol=1e-10, atol=1e-14)
    )
    assert not np.any(np.isnan(phi_precond)), "dense_preconditioned solve produced NaN"

    mxg, nx = raw_grid.mxg, raw_grid.nx
    interior_x = slice(mxg, nx - mxg)
    max_abs_diff = np.max(np.abs(phi_precond[interior_x] - phi_dense[interior_x]))
    max_abs_dense = np.max(np.abs(phi_dense[interior_x]))
    rel_diff = max_abs_diff / max_abs_dense
    assert rel_diff < 1e-3, (
        f"dense_preconditioned vs dense: max relative diff {rel_diff:.3e} (tolerance 1e-3)"
    )


def test_dense_preconditioned_matches_dense_on_flat_grid():
    RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "vorticity_ny16"
    NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)
    _check_dense_preconditioned_matches_dense(
        RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc",
        RUN_DIR / "data" / "BOUT.dmp.0.nc",
        toroidal_y=False,
        normalization=NORMALIZATION,
    )


def test_dense_preconditioned_matches_dense_on_curved_grid():
    RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "vorticity_curved"
    NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
    _check_dense_preconditioned_matches_dense(
        RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc",
        RUN_DIR / "data" / "BOUT.dmp.0.nc",
        toroidal_y=True,
        normalization=NORMALIZATION,
    )
