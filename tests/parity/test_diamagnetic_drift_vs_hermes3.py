"""Tier-2/3 parity check: bsting_lite's diamagnetic drift
(physics/drifts.py::diamagnetic_drift_sources, an Arakawa-bracket density/
momentum/energy_source correction) against a real, compiled hermes-3 run
using ``diamagnetic_drift_fci`` -- the FCI-specific variant (selected since
every bsting_lite grid is FCI; the non-FCI ``diamagnetic_drift`` uses a
different, tokamak-only formula).

Isolation strategy matches anomalous_diffusion_3d_ny16: h+'s own Nh+/NVh+/
Ph+ initial profiles vary in x and z (both needed to exercise the Arakawa
bracket, which mixes x- and z-derivatives) but not y, and this grid is a
shear-free straight slab, so evolve_density/momentum/pressure's own
parallel-advection terms vanish identically -- h+'s ddt(N)/ddt(NV)/ddt(P)
then isolate *only* the diamagnetic-drift contribution. e's own fields are
kept spatially uniform so it contributes nothing but a constant background,
same as anomalous_diffusion_3d_ny16.

x and z terms are summed, not multiplied, in the initial ``function=``
profiles -- avoids the confirmed FieldFactory bug where a product of x- and
z-varying trig terms evaluates to exactly 0 everywhere for a species'
initial profile (see anomalous_diffusion_3d_ny16's own note); a sum still
gives nonzero df/dx and df/dz independently, which is all the bracket needs.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.physics.drifts import diamagnetic_drift_sources
from bsting_lite.physics.evolve_density import evolve_density
from bsting_lite.physics.evolve_momentum import evolve_momentum
from bsting_lite.physics.evolve_pressure import evolve_pressure
from bsting_lite.operators.finite_volume import build_fv_geometry

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "diamagnetic_drift_ny16"
GRID_FILE = RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)
AA_H, Z_H = 1.0, 1.0


def test_diamagnetic_drift_matches_hermes3_via_full_evolve():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)

    N = get_field(DMP_FILE, "Nh+", t_index=0)
    NV = get_field(DMP_FILE, "NVh+", t_index=0)
    P = get_field(DMP_FILE, "Ph+", t_index=0)
    Nlim = np.maximum(N, 1e-5)
    V = NV / (AA_H * Nlim)
    T = P / Nlim

    density_source, momentum_source, energy_source = diamagnetic_drift_sources(
        N, T, P, NV, Z_H, geometry
    )
    density_source = np.asarray(density_source)
    momentum_source = np.asarray(momentum_source)
    energy_source = np.asarray(energy_source)

    ddt_N = np.asarray(evolve_density(N, V, density_source, transform, fv_geometry))
    ddt_NV = np.asarray(
        evolve_momentum(N, NV, P, AA_H, geometry, transform, momentum_source=momentum_source)
    )
    ddt_P = np.asarray(
        evolve_pressure(N, P, V, AA_H, geometry, transform, fv_geometry, energy_source=energy_source)
    )

    ddt_N_hermes3 = get_field(DMP_FILE, "ddt(Nh+)", t_index=0)
    ddt_NV_hermes3 = get_field(DMP_FILE, "ddt(NVh+)", t_index=0)
    ddt_P_hermes3 = get_field(DMP_FILE, "ddt(Ph+)", t_index=0)

    mxg = raw_grid.mxg
    # doubly-safe interior: arakawa_bracket has no FCI-boundary flagging in
    # x, so a point's own x-neighbours must also be real interior points too
    # (same note as div_a_grad_perp_fv/test_anomalous_diffusion_3d).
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
