"""Tier-2/3 parity check: bsting_lite's physics/neutral_mixed.py on a REAL
curved, non-orthogonal FCI grid (fci-example-1's W7-X grid) --
test_neutral_mixed_vs_hermes3.py only exercised this on a flat/orthogonal
straight-slab MMS grid.

Same single self-contained neutral species and "group-2 minimal" scope as
neutral_mixed_ny32 (neutral_conduction=false, neutral_viscosity=false,
isMMS=false, use_finite_difference=false, dissipative=true, lax_flux=true,
parallel_dirichlet=true, evolve_momentum=true -- every option at hermes-3's
own default). x/y/z all simultaneously nonzero in the initial profile so
both the perpendicular (dagp_fv) and parallel/wall-boundary terms are
exercised on this real curved grid, unlike the flat-grid test.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.fci.transform import build_fci_transform, ydown
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_dagp_fv_fields, load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.operators.perpendicular import resolve_dagp_fv_factors
from bsting_lite.physics.neutral_mixed import neutral_mixed

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "neutral_mixed_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
# hermes-3's own default: 0.1 eV / Tnorm.
TEMPERATURE_FLOOR_NORM = 0.1 / NORMALIZATION.Tnorm
# hermes-3's own default: 0.1 m / rho_s0.
NEUTRAL_LMAX_NORM = 0.1 / NORMALIZATION.rho_s0


def test_neutral_mixed_matches_hermes3_on_curved_grid():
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

    # Tightened 2026-07-09 from an untested "< 1e-8" bound (recorded in
    # metadata.json without ever checking the actual achieved number) to
    # 5e-12, ~5x the real worst case (1.85e-12). Investigated, not just
    # measured: this residual is NOT the same class of bug as every other
    # curved-grid floor this project has found and fixed (all were genuine
    # formula/ordering mismatches vs hermes-3's C++). Evidence instead
    # points to floating-point cancellation inherent to the finite-volume
    # divergence stencil (div_a_grad_perp_fv, shared with
    # anomalous_diffusion_3d) when the local diffusion coefficient is
    # large: at this test's worst point, Dnn ~558 (vs O(1) anomalous_D/chi/
    # nu everywhere else this stencil has been validated), and the
    # per-field relative error is ~1.1e-7 (~7 significant digits retained
    # instead of float64's usual ~15-16) -- consistent with two
    # mathematically-equivalent but differently-ordered flux-difference
    # computations (bsting_lite's vs hermes-3's) each individually computing
    # much-larger-than-final-answer face fluxes that nearly cancel. The
    # residual also grows smoothly across the outer ~third of the domain
    # (x=24..32) rather than spiking only at guard-cell-adjacent points,
    # unlike every previously-fixed x-boundary-interpolation bug. Not
    # proven via direct hermes-3 C++ instrumentation (the standard this
    # project's other confirmed bugs were held to) -- flagged as a
    # plausible, evidence-based explanation, not a certainty. See
    # PARITY.md's Neutrals table and Change log.
    for name, mine, hermes3 in (
        ("density", ddt_N, ddt_N_hermes3),
        ("momentum", ddt_NV, ddt_NV_hermes3),
        ("pressure", ddt_P, ddt_P_hermes3),
    ):
        diff = np.abs(mine - hermes3)[mask]
        assert diff.max() < 5e-12, f"{name}: max abs diff {diff.max():.3e} (tolerance 5e-12)"


def test_neutral_mixed_wall_boundary_matches_hermes3_at_boundary_points():
    """Task #180 (scope corrected task #184): unlike the test above (which
    masks every boundary point out entirely), this checks ``ddt(Nh)``/
    ``ddt(Ph)`` AT real boundary points -- both the ``double_outer`` points
    where ``extrapolate_sheath_o2``'s ``valid()==0`` O1 fallback (real
    hermes-3: ``parallel_boundary_region.hxx:85-92``) kicks in, and the
    ordinary single-outer-boundary points the wall BC applies to normally.

    **Outer-x only** (task #184 correction): real hermes-3's ``neutral_
    mixed.cxx:32`` uses the same ``YBoundary`` class as ``sheath_boundary_
    parallel.cxx``, whose ``inner_x`` option defaults ``false`` and is
    never set by any real example's species section -- confirmed from
    source. Task #180's original version wrongly assumed this wall BC
    applies at every ``is_boundary`` point (inner and outer); fixed to
    match ``sheath_boundary_parallel``'s own outer-only convention.

    **Inner-boundary-crossing points deliberately excluded, not just
    unmasked and hoped-for**: every one of the 792 points on this grid
    touching an inner-x crossing (all at x=2, the innermost physical
    cell) shows an enormous, systematic mismatch against hermes-3's own
    dumped ``ddt()`` (density up to 197, pressure up to 328, momentum up
    to 1.3e9) -- confirmed NOT a bsting_lite formula bug: with the
    outer-only fix applied, bsting_lite computes an ordinary, physically
    sane value at every one of these points (no override active at all,
    since none is supposed to apply there), while hermes-3's own reference
    is the wild one. Since NO component in this validation run's config
    processes inner-x crossings for this species (`inner_x=false`
    everywhere, confirmed from source), hermes-3's own guard-cell/``ddt()``
    value at these specific points has no real physics writing it -- not a
    meaningful reference to match, on either side. Excluded with this
    explicit justification (same rigor standard as the disable_ddt/MMS
    reference-trap lesson from task #179's own investigation), not swept
    under a loose tolerance.
    """
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    grid_dagp_fv = load_dagp_fv_fields(GRID_FILE)
    dagp_fv_factors = resolve_dagp_fv_factors(geometry, NORMALIZATION, grid_dagp_fv=grid_dagp_fv)

    N = get_field(DMP_FILE, "Nh", t_index=0)
    NV = get_field(DMP_FILE, "NVh", t_index=0)
    P = get_field(DMP_FILE, "Ph", t_index=0)

    ddt_N, _ddt_NV, ddt_P = neutral_mixed(
        N, NV, P, AA=1.0, geometry=geometry, transform=transform, fv_geometry=fv_geometry,
        dagp_fv_factors=dagp_fv_factors,
        temperature_floor_eV_normalized=TEMPERATURE_FLOOR_NORM,
        neutral_lmax=NEUTRAL_LMAX_NORM,
    )
    ddt_N, ddt_P = np.asarray(ddt_N), np.asarray(ddt_P)

    ddt_N_hermes3 = get_field(DMP_FILE, "ddt(Nh)", t_index=0)
    ddt_P_hermes3 = get_field(DMP_FILE, "ddt(Ph)", t_index=0)

    mxg = raw_grid.mxg
    interior_x = np.zeros(N.shape, dtype=bool)
    interior_x[mxg : raw_grid.nx - mxg] = True

    fwd_boundary = np.asarray(transform.forward.is_boundary)
    bwd_boundary = np.asarray(transform.backward.is_boundary)
    fwd_outer = np.asarray(transform.forward.is_boundary_outer)
    bwd_outer = np.asarray(transform.backward.is_boundary_outer)
    # Any point touching an inner-x crossing on either side -- excluded,
    # see docstring above for why.
    inner_touch = (fwd_boundary & ~fwd_outer) | (bwd_boundary & ~bwd_outer)
    any_boundary = fwd_boundary | bwd_boundary
    check_mask = any_boundary & ~inner_touch & interior_x

    assert check_mask.any(), "expected this grid to have physical outer-boundary points to check"
    assert inner_touch[interior_x].any(), (
        "expected this grid to have physical inner-boundary points (the excluded category) -- "
        "if this grid no longer has any, the exclusion above is dead code and should be removed"
    )

    for name, mine, hermes3 in (("density", ddt_N, ddt_N_hermes3), ("pressure", ddt_P, ddt_P_hermes3)):
        diff = np.abs(mine - hermes3)[check_mask]
        assert diff.max() < 1e-11, (
            f"{name} at outer-boundary points: max abs diff {diff.max():.3e} (tolerance 1e-11)"
        )


def test_neutral_mixed_wall_boundary_double_fallback_is_load_bearing():
    """Confirms task #180's fix is not a no-op: without it (extrapolate_
    sheath_o2 always using its O2 form), the wall-boundary guard-cell
    override value at double_outer points differs measurably from the
    now-correct O1 fallback."""
    import bsting_lite.physics.sheath_boundary_parallel as sbp
    from bsting_lite.physics.neutral_mixed import neutral_wall_boundary_values

    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    transform = build_fci_transform(raw_grid)
    N = get_field(DMP_FILE, "Nh", t_index=0)
    NV = get_field(DMP_FILE, "NVh", t_index=0)
    P = get_field(DMP_FILE, "Ph", t_index=0)
    V = NV / np.maximum(N, 1e-10)
    N_down = np.asarray(ydown(N, transform))

    mxg = raw_grid.mxg
    interior_x = np.zeros(N.shape, dtype=bool)
    interior_x[mxg : raw_grid.nx - mxg] = True
    double_outer = (
        np.asarray(transform.forward.is_boundary_outer) & np.asarray(transform.backward.is_boundary_outer)
    ) & interior_x

    valid = ~double_outer
    N_next_fixed, _, _ = neutral_wall_boundary_values(N, N_down, V, P, valid)
    N_next_always_o2, _, _ = neutral_wall_boundary_values(N, N_down, V, P, True)

    diff = np.abs(np.asarray(N_next_fixed) - np.asarray(N_next_always_o2))[double_outer]
    assert diff.max() > 1e-3, (
        f"expected the O1-vs-O2 fallback to measurably change the guard value at double_outer "
        f"points, got max diff {diff.max():.3e}"
    )
