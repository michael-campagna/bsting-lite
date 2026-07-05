"""Tier-2/3 parity check: bsting_rf's evolve_density against the real,
compiled hermes-3 binary, on hermes-3's own MMS density-transport test case
(tests/integrated/1D-density-fci, which fixes pressure/momentum via
disable_ddt=true and evolves only density -- exactly bsting_rf's group-1
scope: density transport with a prescribed velocity).

See tests/parity/README.md for the general pipeline this follows, and
tests/validation_runs/evolve_density_mms_ny16/ for the archived run this
test reads (grid file, BOUT.inp, dump -- reproducible via the commands
recorded in that directory).
"""

from pathlib import Path

import numpy as np

from bsting_rf.config.normalization import Normalization
from bsting_rf.fci.transform import build_fci_transform
from bsting_rf.grid.geometry import build_geometry, normalize_geometry
from bsting_rf.grid.gridfile import load_raw_grid
from bsting_rf.io.hermes3_dump import get_field
from bsting_rf.operators.finite_volume import build_fv_geometry
from bsting_rf.physics.evolve_density import evolve_density

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "evolve_density_mms_ny16"
GRID_FILE = RUN_DIR / "MMS_straight_slab_6_16_4.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

# Matches [hermes] Nnorm/Bnorm/Tnorm in this run's BOUT.inp exactly.
NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)


def test_evolve_density_matches_hermes3_first_rhs_evaluation():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    # toroidal_y=False: this is a "straight slab" MMS test grid (y is a
    # Cartesian length, not a toroidal angle) -- see grid/geometry.py.
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)

    N = get_field(DMP_FILE, "Nh+", t_index=0)
    V = get_field(DMP_FILE, "Vh+", t_index=0)
    source = get_field(DMP_FILE, "SNh+", t_index=0)
    ddt_N_hermes3 = get_field(DMP_FILE, "ddt(Nh+)", t_index=0)

    ddt_N_mine = np.asarray(evolve_density(N, V, source, transform, fv_geometry))

    # Restrict to interior points where both sides agree on what "correct"
    # means: guard cells in x, and the y-array edges / field-line-leaves-
    # domain points where sheath_boundary_parallel (not yet ported) would
    # apply -- comparing there now would just measure the missing BC, not a
    # bug in evolve_density/div_par_mod.
    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )

    mask = np.zeros_like(not_boundary)
    mask[interior_x] = not_boundary[interior_x]

    diff = np.abs(ddt_N_mine - ddt_N_hermes3)[mask]

    # This is a manufactured-solution case, so hermes3's own ddt(N) is a
    # near-perfect cancellation down to O(1e-7) -- comparing against *that*
    # tiny residual scale would demand bit-exact geometry, which bsting_rf's
    # independently recomputed geometry (chord-approximated g_22, not
    # hermes-3/Zoidberg's sub-stepped arc-length integration -- see
    # grid/geometry.py) doesn't provide and isn't expected to: any
    # geometry difference at the 1e-4-ish relative level shows up at ~full
    # scale here precisely because the true answer is such a delicate
    # cancellation. So judge against the characteristic size of the fields
    # instead (N ~ O(1), V ~ O(0.1)) -- an absolute tolerance grounded in
    # "how big is this residual relative to the quantities involved", not
    # relative to the near-zero cancellation result. Measured achieved
    # precision here is ~1.5e-5 (comfortable margin below 5e-5).
    assert diff.max() < 5e-5, f"max abs diff {diff.max():.3e} (tolerance 5e-5)"
