"""Tier-2/3 parity check: bsting_lite's ``sheath_boundary=true`` radial (X)
phi Dirichlet value (``physics/vorticity.py::sheath_phi_boundary_value``,
task #131) against a real, compiled hermes-3 run.

Isolates *only* the Vort -> phi elliptic solve and its X boundary
condition, same pattern as ``test_laplacian_vs_hermes3.py`` (every optional
``ddt(Vort)`` term off) -- ``[vorticity] sheath_boundary = true`` is the
only thing that differs from that test's own reference config. Confirmed
from ``vorticity.cxx:404-460``: with ``phi_boundary_relax=false`` and
``sheath_boundary=true``, the guard-cell value is set as
``phi(guard) = 2*phivalue - phi(interior)``, ``phivalue = sheathmult *
z_average(Te)`` at the boundary-adjacent real column, ``sheathmult =
log(0.5*sqrt(1/(Me_Mp*PI)))`` -- exactly the "value AT THE FACE between
guard and first real cell" convention this port's ``solve_phi``'s
``dirichlet_value_inner``/``_outer`` (dense-family) already implements, so
no new boundary-row plumbing is needed here beyond passing the right value.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.laplacian import build_laplacian_coeffs, factorize_laplacian_per_plane
from bsting_lite.physics.vorticity import sheath_phi_boundary_value, solve_phi

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "vorticity_sheath_boundary_x_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
AVERAGE_ATOMIC_MASS = 1.0
AA_ELECTRON = 1.0 / 1836.0


def test_sheath_boundary_x_phi_matches_hermes3():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), NORMALIZATION)
    mxg = raw_grid.mxg
    nx = raw_grid.nx

    # Same t_index=1 convention as test_laplacian_vs_hermes3.py: phi is
    # exactly 0.0 (pre-solve constructor default) at t_index=0.
    Vort = get_field(DMP_FILE, "Vort", t_index=1)
    # Te wasn't dumped directly (no [e] diagnose=true in this run's BOUT.inp
    # -- only [vorticity] diagnose=true) -- reconstruct it from Pe/Ne, which
    # is exactly what hermes-3 itself does internally when temperature isn't
    # independently evolved (see sheath_boundary_parallel.cxx's own
    # `Pe / Ne` fallback for the same situation).
    Ne = get_field(DMP_FILE, "Ne", t_index=1)
    Pe = get_field(DMP_FILE, "Pe", t_index=1)
    Te = Pe / Ne
    phi_hermes3 = get_field(DMP_FILE, "phi", t_index=1)

    Te_inner_col = Te[mxg : mxg + 1]
    Te_outer_col = Te[nx - mxg - 1 : nx - mxg]
    dirichlet_inner = sheath_phi_boundary_value(Te_inner_col, AA_ELECTRON)
    dirichlet_outer = sheath_phi_boundary_value(Te_outer_col, AA_ELECTRON)

    C = AVERAGE_ATOMIC_MASS / geometry.Bxy**2
    coeffs = build_laplacian_coeffs(geometry, C, all_terms=True, nonuniform=True)
    factorization = factorize_laplacian_per_plane(coeffs, geometry)

    phi_mine = solve_phi(
        Vort, 0.0, geometry, AVERAGE_ATOMIC_MASS,
        factorization=factorization, method="dense",
        dirichlet_value_inner=dirichlet_inner, dirichlet_value_outer=dirichlet_outer,
    )
    phi_mine = np.asarray(phi_mine)

    interior_x = slice(mxg, nx - mxg)
    diff = np.abs(phi_mine - phi_hermes3)[interior_x]
    rel = diff.max() / np.abs(phi_hermes3[interior_x]).max()
    assert rel < 1e-6, f"max relative diff {rel:.3e} (tolerance 1e-6)"

    # Directly check the guard-cell Dirichlet values themselves too --
    # isolates sheath_phi_boundary_value's formula from the solve.
    inner_guard = phi_hermes3[mxg - 1]
    inner_face_value = 0.5 * (inner_guard + phi_hermes3[mxg])
    outer_guard = phi_hermes3[nx - mxg]
    outer_face_value = 0.5 * (outer_guard + phi_hermes3[nx - mxg - 1])

    inner_diff = np.abs(np.asarray(dirichlet_inner) - inner_face_value)
    outer_diff = np.abs(np.asarray(dirichlet_outer) - outer_face_value)
    assert inner_diff.max() < 1e-6, f"inner Dirichlet value max diff {inner_diff.max():.3e}"
    assert outer_diff.max() < 1e-6, f"outer Dirichlet value max diff {outer_diff.max():.3e}"
