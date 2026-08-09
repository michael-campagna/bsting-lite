"""Tier-2/3 parity check: bsting_lite's physics/neutral_mixed.py
``neutral_conduction``/``neutral_viscosity`` terms (task #122, 2026-07-13)
against a real, compiled hermes-3 run on the curved fci-example-1 grid.

Both real-C++-default *off* -- never previously exercised against a real
hermes-3 run in this project (neutral_mixed_ny32/neutral_mixed_curved both
leave them at their default False). Same single self-contained neutral
species and grid as neutral_mixed_curved, just with both flags flipped on
-- see tests/validation_runs/neutral_mixed_conduction_viscosity_curved.

Tolerance: neutral_mixed_curved's own established curved-grid floor for
this exact grid/profile is ~1.85e-12 (root-caused, not just measured --
see test_neutral_mixed_curved_vs_hermes3.py's own docstring -- floating-
point cancellation in div_a_grad_perp_fv when the local diffusion
coefficient Dnn is large, ~558 at the worst point). kappa_n/eta_n here are
built directly from that same Dnn (kappa_n = 2.5*Dnn*Nlim), so a
comparable floor from the same mechanism was expected -- confirmed:
actual achieved max abs diff is 1.09e-12 (density) / 2.09e-12 (momentum) /
1.81e-12 (pressure), essentially the same floor as the base physics, not
worse despite the extra operator (div_par_k_grad_par_mod) and extra term
(-(2/3)*V*viscosity_source) layered on top. Tolerance set to 5e-12,
~2.4x the worst observed, matching neutral_mixed_curved's own margin
convention.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_dagp_fv_fields, load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.operators.perpendicular import resolve_dagp_fv_factors
from bsting_lite.physics.neutral_mixed import neutral_mixed

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "neutral_mixed_conduction_viscosity_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
TEMPERATURE_FLOOR_NORM = 0.1 / NORMALIZATION.Tnorm
NEUTRAL_LMAX_NORM = 0.1 / NORMALIZATION.rho_s0
TOL = 5e-12


def test_neutral_mixed_conduction_viscosity_matches_hermes3():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    grid_dagp_fv = load_dagp_fv_fields(GRID_FILE)
    assert grid_dagp_fv is not None, "expected this grid to carry Zoidberg's dagp_fv_* fields"
    dagp_fv_factors = resolve_dagp_fv_factors(geometry, NORMALIZATION, grid_dagp_fv=grid_dagp_fv)

    N = get_field(DMP_FILE, "Nh", t_index=0)
    NV = get_field(DMP_FILE, "NVh", t_index=0)
    P = get_field(DMP_FILE, "Ph", t_index=0)

    ddt_N, ddt_NV, ddt_P = neutral_mixed(
        N, NV, P, AA=1.0, geometry=geometry, transform=transform, fv_geometry=fv_geometry,
        dagp_fv_factors=dagp_fv_factors,
        temperature_floor_eV_normalized=TEMPERATURE_FLOOR_NORM,
        neutral_lmax=NEUTRAL_LMAX_NORM,
        neutral_conduction=True,
        neutral_viscosity=True,
    )
    ddt_N, ddt_NV, ddt_P = np.asarray(ddt_N), np.asarray(ddt_NV), np.asarray(ddt_P)

    ddt_N_hermes3 = get_field(DMP_FILE, "ddt(Nh)", t_index=0)
    ddt_NV_hermes3 = get_field(DMP_FILE, "ddt(NVh)", t_index=0)
    ddt_P_hermes3 = get_field(DMP_FILE, "ddt(Ph)", t_index=0)

    mxg = raw_grid.mxg
    interior_x = slice(mxg + 1, raw_grid.nx - mxg - 1)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    mask[interior_x] = not_boundary[interior_x]

    for name, mine, hermes3 in (
        ("density", ddt_N, ddt_N_hermes3),
        ("momentum", ddt_NV, ddt_NV_hermes3),
        ("pressure", ddt_P, ddt_P_hermes3),
    ):
        diff = np.abs(mine - hermes3)[mask]
        assert diff.max() < TOL, f"{name}: max abs diff {diff.max():.3e} (tolerance {TOL})"
