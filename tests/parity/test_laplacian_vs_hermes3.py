"""Tier-2/3 parity check: bsting_lite's Laplacian invert
(operators/laplacian.py, the elliptic solve behind vorticity's Vort -> phi
step) against a real, compiled hermes-3 run.

Real hermes-3 FCI examples (examples/fci/blob2d-te-ti, examples/stellarator/
diffusion-flow-evolveT) explicitly set ``[vorticity:laplacian] type =
petsc`` -- the actual *default* Laplacian type ("tri", a z-FFT/tridiagonal
solver) throws "tridagMatrix does not yet work with 3D metric" on any real
FCI grid, confirmed empirically (FCI's nonzero g13 breaks z-FFT
separability). This test's own config uses the same ``petsc`` backend, with
every optional vorticity physics term (diamagnetic, diamagnetic_
polarisation, exb_advection, phi_dissipation, ...) turned off, isolating
*only* the Vort -> phi elliptic solve -- not vorticity's own ddt(Vort)
equation (a separate, much larger port, not attempted here).

Two real findings from getting this to pass:

1. hermes-3's own real-space (not spectral) discretization for FCI grids is
   ``LaplacePetsc``'s ``Coeffs()`` function (in BOUT-dev's
   petsc_laplace.cxx) -- a completely different, independently-implemented
   operator from this project's own Zoidberg-derived ``div_a_grad_perp_fv``/
   dagp_fv, even though both notionally represent the same continuum PDE
   (D*Laplace_perp(x) + (1/C)*Grad_perp(C).Grad_perp(x) = B). Confirmed from
   source: petsc_laplace.cxx computes its stencil directly from g11/g13/g33/
   G1/G3 via central differences, never touching FCI::dagp_fv at all -- the
   same "two valid discretizations of one continuum operator disagree at
   the discrete level" situation already found for dagp_fv vs a metric-
   tensor approximation (see operators/perpendicular.py's own docstring).
2. With default (0) inner/outer boundary flags, hermes-3's own elaborate
   x0-boundary-averaging code in vorticity.cxx (for INVERT_SET-style boundary
   conditions) has *no effect* on the actual solve -- flags=0 hardcodes a
   plain zero-Dirichlet condition at the cell face between the guard and
   first real column (2-guard-cell convention, matching this project's own
   ``dirichlet_o2``), confirmed both by reading BOUT-dev's own flag-meaning
   doc comments and empirically (this port's plain zero-Dirichlet boundary
   rows reproduce hermes-3's real solve).

Achieved precision here (~1.5e-8 relative) is limited by hermes-3's own
PETSc KSP convergence tolerance, not this port's discretization: with the
default (rtol=1e-5) PETSc tolerance the mismatch was ~3e-6 relative;
tightening PETSc's own rtol to 1e-12 (this test's config) shrank it to
~1.5e-8, while this port's own GMRES residual (against its own assembled
system) was already ~1e-16 regardless -- i.e. the two solves agree to the
combined precision both sides can plausibly claim.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.laplacian import build_laplacian_coeffs, solve_laplacian

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "laplacian_ny16"
GRID_FILE = RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)
AVERAGE_ATOMIC_MASS = 1.0  # vorticity's own default


def test_laplacian_invert_matches_hermes3():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)

    # Vort is (deliberately) unevolved in this run -- every term that would
    # change ddt(Vort) is off, confirmed ddt(Vort) ~ 5e-9 at t=0 -- so its
    # value is the same at both dump time indices. phi, however, is exactly
    # 0.0 at t=0 (the Vorticity component's own pre-solve constructor
    # default, before the first real transform() call is ever recorded to
    # the dump) and only takes its real, solved value from t=1 onward.
    Vort = get_field(DMP_FILE, "Vort", t_index=1)
    phi_hermes3 = get_field(DMP_FILE, "phi", t_index=1)

    C = AVERAGE_ATOMIC_MASS / geometry.Bxy**2
    coeffs = build_laplacian_coeffs(geometry, C, all_terms=True, nonuniform=True)

    b = Vort * geometry.Bxy**2 / AVERAGE_ATOMIC_MASS
    mxg = raw_grid.mxg
    nx = raw_grid.nx
    ix = np.arange(nx)[:, None, None]
    boundary_rows = (ix == mxg - 1) | (ix == mxg - 2) | (ix == nx - mxg) | (ix == nx - mxg + 1)
    b = np.where(boundary_rows, 0.0, b)

    phi_mine = solve_laplacian(b, coeffs, geometry, tol=1e-13, atol=1e-16, restart=200, maxiter=50)
    phi_mine = np.asarray(phi_mine)

    interior_x = slice(mxg, nx - mxg)
    diff = np.abs(phi_mine - phi_hermes3)[interior_x]
    rel = diff.max() / np.abs(phi_hermes3[interior_x]).max()
    assert rel < 1e-6, f"max relative diff {rel:.3e} (tolerance 1e-6)"
