"""Tier-2/3 parity check (task #179): bsting_lite's evolve_density.py
sheath-boundary N/V override, against the real, compiled hermes-3 binary.

Sibling to test_sheath_boundary_parallel_vs_hermes3.py (same override
mechanism, ``sheath_boundary_parallel.py::ion_boundary_values``), but
checking ``ddt(Nh+)`` instead of ``ddt(NVh+)`` -- a check that never
previously existed anywhere in this project's test suite. Real hermes-3's
``evolve_density.cxx:270`` (``N.setBoundaryTo(get<Field3D>(species
["density"]))``) re-syncs the density field's own boundary from
``sheath_boundary_parallel.cxx``'s already-computed sheath-corrected value
immediately before its own ``FV::Div_par_mod`` advection call -- confirmed
from source. Until task #179, ``physics/evolve_density.py`` had no
equivalent mechanism at all, even though ``evolve_momentum.py``/
``evolve_pressure.py`` already had the analogous fix.

Uses ``sheath_boundary_electron_zero_current_curved`` (the real curved
W7-X grid reference), NOT ``sheath_boundary_parallel_ny32_v2`` (the small
flat MMS grid the momentum test uses) -- that MMS run sets
``[Nh+] disable_ddt = true``, so its own dumped ``ddt(Nh+)`` is EXACTLY
0.0 everywhere (a deliberate MMS test-fixture freeze, isolating momentum
only), making it structurally useless as a density reference. An initial
attempt at this fix used that run anyway, found the comparison got WORSE
with the override, and the fix was wrongly reverted before this was
caught -- see PARITY.md's task #179 entry for the full story, including
the SEPARATE real bug (``sheath_boundary_parallel.py`` missing the
``valid()==0`` "double-outer" O1 fallback for ``limit_free``/
``extrapolate_grad_o2``, only ever wired for phi in task #136) that
`ddt(Nh+)`'s comparison against this curved-grid reference actually
exposed and led to fixing.

Tolerance (`8e-5`, not machine precision): the residual left after the
double-outer fix is now the same order of magnitude/character as
momentum's own already-accepted, not-fully-root-caused floor
(`TOL_WITH_VORTICITY["momentum"] = 2.5e-4` in test_sheath_boundary_electron_
vs_hermes3.py) -- concentrated at single-direction (not double-outer)
outer-boundary points, plausibly the same already-documented
`ion_sum_term`/`limit_free` FCI-companion-value simplification noted in
PARITY.md's sheath_boundary_parallel.cxx row, not a newly-introduced bug.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.fci.transform import build_fci_transform, ydown, yup
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.physics.evolve_density import evolve_density
from bsting_lite.physics.sheath_boundary_parallel import ion_boundary_values

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "sheath_boundary_electron_zero_current_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
AA = 1.0  # h+ mass number
Z = 1.0  # h+ charge
DENSITY_FLOOR = 1e-5
TOL = 8e-5


def test_evolve_density_sheath_boundary_matches_hermes3():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)

    Nh = get_field(DMP_FILE, "Nh+", t_index=0)
    Ph = get_field(DMP_FILE, "Ph+", t_index=0)
    Th = get_field(DMP_FILE, "Th+", t_index=0)
    NVh = get_field(DMP_FILE, "NVh+", t_index=0)
    Ne = get_field(DMP_FILE, "Ne", t_index=0)
    Te = get_field(DMP_FILE, "Te", t_index=0)
    ddt_N_hermes3 = get_field(DMP_FILE, "ddt(Nh+)", t_index=0)

    Nlim = np.maximum(Nh, DENSITY_FLOOR)
    Vh = NVh / (AA * Nlim)

    Nh_up, Nh_down = np.asarray(yup(Nh, transform)), np.asarray(ydown(Nh, transform))
    Th_up, Th_down = np.asarray(yup(Th, transform)), np.asarray(ydown(Th, transform))
    Ph_up, Ph_down = np.asarray(yup(Ph, transform)), np.asarray(ydown(Ph, transform))
    Ne_up, Ne_down = np.asarray(yup(Ne, transform)), np.asarray(ydown(Ne, transform))
    Te_up, Te_down = np.asarray(yup(Te, transform)), np.asarray(ydown(Te, transform))

    double_outer = np.asarray(transform.forward.is_boundary_outer) & np.asarray(transform.backward.is_boundary_outer)
    valid = ~double_outer

    Ni_next_fwd, _Pi_next_fwd, Vi_next_fwd = ion_boundary_values(
        +1.0, Nh, Nh_down, Th, Th_down, Ph, Ph_down, Vh, Ne, Ne_down, Te, Te_down, Z, AA, valid=valid,
    )
    Ni_next_bwd, _Pi_next_bwd, Vi_next_bwd = ion_boundary_values(
        -1.0, Nh, Nh_up, Th, Th_up, Ph, Ph_up, Vh, Ne, Ne_up, Te, Te_up, Z, AA, valid=valid,
    )

    ddt_N_mine = np.asarray(
        evolve_density(
            Nh, Vh, source=np.zeros_like(Nh), transform=transform, fv_geometry=fv_geometry,
            N_up_bndry=Ni_next_fwd, N_down_bndry=Ni_next_bwd,
            V_up_bndry=Vi_next_fwd, V_down_bndry=Vi_next_bwd,
        )
    )

    is_boundary = np.asarray(transform.forward.is_boundary) | np.asarray(transform.backward.is_boundary)
    diff = np.abs(ddt_N_mine - ddt_N_hermes3)[interior_x]
    boundary_here = is_boundary[interior_x]

    assert boundary_here.any(), "test grid has no boundary points to check -- picked the wrong grid"
    assert diff[boundary_here].max() < TOL, (
        f"max abs diff at boundary points {diff[boundary_here].max():.3e} (tolerance {TOL:.1e})"
    )
    assert diff[~boundary_here].max() < 1e-6, (
        f"max abs diff at non-boundary points {diff[~boundary_here].max():.3e} (tolerance 1e-6) "
        "-- adding the *_bndry override machinery should not perturb interior points at all"
    )


def test_evolve_density_without_override_disagrees_more_at_boundary():
    """Confirms the fix is load-bearing: WITHOUT the override, ddt(N) at
    boundary points should disagree with hermes-3 MORE than with it."""
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)

    Nh = get_field(DMP_FILE, "Nh+", t_index=0)
    NVh = get_field(DMP_FILE, "NVh+", t_index=0)
    ddt_N_hermes3 = get_field(DMP_FILE, "ddt(Nh+)", t_index=0)
    Nlim = np.maximum(Nh, DENSITY_FLOOR)
    Vh = NVh / (AA * Nlim)

    ddt_N_no_override = np.asarray(
        evolve_density(Nh, Vh, source=np.zeros_like(Nh), transform=transform, fv_geometry=fv_geometry)
    )

    is_boundary = np.asarray(transform.forward.is_boundary) | np.asarray(transform.backward.is_boundary)
    diff_no_override = np.abs(ddt_N_no_override - ddt_N_hermes3)[interior_x]
    boundary_here = is_boundary[interior_x]

    assert diff_no_override[boundary_here].max() > TOL * 5, (
        "expected a clearly larger disagreement at boundary points without the sheath override "
        f"(got {diff_no_override[boundary_here].max():.3e}, tolerance-with-override is {TOL:.1e})"
    )
