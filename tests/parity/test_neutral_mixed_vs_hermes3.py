"""Tier-2/3 parity check: bsting_lite's physics/neutral_mixed.py (a
self-contained neutral species -- density+momentum+pressure evolved
together, unlike ions/electrons' evolve_density+momentum+pressure
composition) against a real, compiled hermes-3 run.

hermes-3's own integrated tests for neutral_mixed on an FCI grid
(1D-neutral-fci etc.) all enable neutral_conduction, neutral_viscosity, and
isMMS -- none of which match the "group-2 minimal" scope this port
implements (see neutral_mixed.py's module docstring). Rather than force-fit
those tests, this uses a custom-built minimal BOUT.inp (following this
project's own established pattern, e.g. sound_speed_ny16,
electron_force_balance_ny16) with every option left at hermes-3's own
default (neutral_conduction=false, neutral_viscosity=false, isMMS=false,
use_finite_difference=false, dissipative=true, lax_flux=true,
parallel_dirichlet=true, evolve_momentum=true) and real, non-MMS smooth
initial profiles (no disable_ddt), so every ddt(Nh)/ddt(NVh)/ddt(Ph) is a
genuine computed value to compare against.

Grid reused from sheath_boundary_parallel_ny32_v2/rhs_combined_ny32
(MMS_straight_slab_8_32_4_True.fci.grid.nc) specifically because it has
real field-line-leaves-the-domain boundary crossings, needed to exercise
neutral_mixed's own wall parallel boundary condition (structurally
different from the ion Bohm sheath -- see neutral_wall_boundary_values).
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

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "neutral_mixed_ny32"
GRID_FILE = RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)
# hermes-3's own default: 0.1 eV / Tnorm.
TEMPERATURE_FLOOR_NORM = 0.1 / NORMALIZATION.Tnorm
# hermes-3's own default: 0.1 m / rho_s0.
NEUTRAL_LMAX_NORM = 0.1 / NORMALIZATION.rho_s0


def test_neutral_mixed_matches_hermes3():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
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
    )
    ddt_N, ddt_NV, ddt_P = np.asarray(ddt_N), np.asarray(ddt_NV), np.asarray(ddt_P)

    ddt_N_hermes3 = get_field(DMP_FILE, "ddt(Nh)", t_index=0)
    ddt_NV_hermes3 = get_field(DMP_FILE, "ddt(NVh)", t_index=0)
    ddt_P_hermes3 = get_field(DMP_FILE, "ddt(Ph)", t_index=0)

    mxg = raw_grid.mxg
    # doubly-safe interior: the perpendicular operator (div_a_grad_perp_fv)
    # has no FCI-boundary flagging in x, so a point's own x-neighbours must
    # also be real interior points too (see
    # test_anomalous_diffusion_3d_vs_hermes3.py's own note on this).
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
        assert diff.max() < 1e-9, f"{name}: max abs diff {diff.max():.3e} (tolerance 1e-9)"
