"""Tier-2/3 parity check: bsting_lite's evolve_density against the real,
compiled hermes-3 binary, on hermes-3's own MMS density-transport test case
(tests/integrated/1D-density-fci, which fixes pressure/momentum via
disable_ddt=true and evolves only density -- exactly bsting_lite's group-1
scope: density transport with a prescribed velocity).

See tests/parity/README.md for the general pipeline this follows, and
tests/validation_runs/evolve_density_mms_ny16/ for the archived run this
test reads (grid file, BOUT.inp, dump -- reproducible via the commands
recorded in that directory).

IMPORTANT, found 2026-07-06 (see PARITY.md change log): hermes-3's own
``SNh+`` diagnostic (species["density_source"]) is *exactly zero* in this
dump, just like ``SNVh+`` in the evolve_momentum MMS test -- it's only
populated when ``tracking`` is enabled, which this run doesn't do. The real
MMS source (``[Nh+] source = 2.2847e-5*cos(y)`` in this run's BOUT.inp) is
instead injected by BOUT++'s generic solver-level MMS machinery, invisible
to the physics-model source code, evaluated at BOUT++'s cell-centre y
location ``(index + 0.5) * dy``. An earlier version of this test read the
(zero) ``SNh+`` diagnostic directly and attributed the resulting ~2.24e-5
residual to "bsting_lite's chord-approximated g_22" -- that explanation was
wrong (retracted; g_22 was independently confirmed to match hermes-3
exactly on this grid, see grid/geometry.py's metric-trust policy). The real
cause was this test omitting the entire MMS source term; with it included,
the achieved precision is ~1.7e-13 (machine precision), matching
evolve_momentum's own fix.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.physics.evolve_density import evolve_density

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "evolve_density_mms_ny16"
GRID_FILE = RUN_DIR / "MMS_straight_slab_6_16_4.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

# Matches [hermes] Nnorm/Bnorm/Tnorm in this run's BOUT.inp exactly.
NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)


def _mms_density_source(ny: int) -> np.ndarray:
    """[Nh+] source = 2.2847e-5*cos(y) from this run's BOUT.inp, evaluated
    at BOUT++'s cell-centre y location (see module docstring)."""
    dy = 2 * np.pi / ny
    y = (np.arange(ny) + 0.5) * dy
    return 2.2847e-5 * np.cos(y)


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
    ddt_N_hermes3 = get_field(DMP_FILE, "ddt(Nh+)", t_index=0)

    source = _mms_density_source(raw_grid.ny).reshape(1, raw_grid.ny, 1)
    source = np.broadcast_to(source, N.shape)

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

    # Machine precision once the real MMS source is included (was ~2.24e-5
    # when the source was wrongly omitted -- see module docstring).
    assert diff.max() < 1e-9, f"max abs diff {diff.max():.3e} (tolerance 1e-9)"
