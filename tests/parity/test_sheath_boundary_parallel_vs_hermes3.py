"""Tier-2/3 parity check: bsting_lite's sheath_boundary_parallel against the
real, compiled hermes-3 binary.

Supersedes the inconclusive first attempt recorded in
tests/validation_runs/sheath_boundary_parallel_ny32/FINDINGS.md. That
attempt tried to read the sheath BC's effect directly off dumped Vh+/NVh+
guard cells and found nothing there -- because SheathBoundaryParallel::
setBoundary() only ever feeds its result into the *same* rhs() call's
Div_par_fvv (inside evolve_momentum's `finally()` pass, which runs after
every component's `transform()` pass, including sheath's), never into a
persisted Field3D guard cell. Now that evolve_momentum exists
(physics/evolve_momentum.py), that pipeline can be reproduced directly:

1. Compute the sheath's guard ("_next") values for Ni/Pi/Vi at every
   boundary point (physics/sheath_boundary_parallel.py::ion_boundary_values),
   using hermes-3's own dumped Nh+/Th+/Ph+/Vh+/Ne/Te as input.
2. Feed those in as evolve_momentum's `*_bndry` overrides (the plumbing this
   validation attempt added -- see evolve_momentum.py's module docstring).
3. Compare the resulting ddt(NVh+) against hermes-3's own, restricted to
   boundary points (the interior-point comparison was already validated by
   test_evolve_momentum_vs_hermes3.py and is included here only as a
   consistency check that adding the override machinery didn't disturb it).

This run's config (tests/validation_runs/sheath_boundary_parallel_ny32_v2/)
deliberately excludes collisions/sound_speed/ion_viscosity/quasineutral/
zero_current (all present in hermes-3's own tests/integrated/
1D-sheathtest-fci) so that ddt(NVh+) is *purely* evolve_momentum +
sheath_boundary_parallel, with nothing else to disentangle. Electrons are
given their own evolve_momentum (not zero_current) purely so hermes-3
allocates real FCI parallel slices on Ve -- sheath_boundary_parallel.cxx's
electron block unconditionally calls dirichlet_o2(Ve, ...), which asserts if
Ve was never communicated (confirmed by hitting exactly this crash with
zero_current, whose derived velocity field is never explicitly
communicated); NVe's actual value is irrelevant since the ion Bohm velocity
formula never reads Ve or phi.

Finding en route to this passing: sheath_boundary_parallel.cxx's main ion
loop computes Ti's sheath-edge value via `limitFree(Ti)` then
`interpolate_sheath_o1`, exactly like Ni/Ne/Te -- NOT via
`extrapolate_sheath_o2` as this port originally (incorrectly) assumed.
Fixed in `ion_bohm_velocity` (physics/sheath_boundary_parallel.py).
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.fci.transform import build_fci_transform, ydown, yup
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.physics.evolve_momentum import evolve_momentum
from bsting_lite.physics.sheath_boundary_parallel import ion_boundary_values

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "sheath_boundary_parallel_ny32_v2"
GRID_FILE = RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)

AA = 1.0  # h+ mass number
Z = 1.0  # h+ charge
DENSITY_FLOOR = 1e-5


def test_sheath_boundary_matches_hermes3_via_evolve_momentum():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    # toroidal_y=False: straight-slab MMS test grid -- see grid/geometry.py.
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    transform = build_fci_transform(raw_grid)

    Nh = get_field(DMP_FILE, "Nh+", t_index=0)
    Ph = get_field(DMP_FILE, "Ph+", t_index=0)
    Th = get_field(DMP_FILE, "Th+", t_index=0)
    NVh = get_field(DMP_FILE, "NVh+", t_index=0)
    Ne = get_field(DMP_FILE, "Ne", t_index=0)
    Te = get_field(DMP_FILE, "Te", t_index=0)
    ddt_NV_hermes3 = get_field(DMP_FILE, "ddt(NVh+)", t_index=0)

    Nlim = np.maximum(Nh, DENSITY_FLOOR)
    Vh = NVh / (AA * Nlim)

    Nh_up, Nh_down = np.asarray(yup(Nh, transform)), np.asarray(ydown(Nh, transform))
    Th_up, Th_down = np.asarray(yup(Th, transform)), np.asarray(ydown(Th, transform))
    Ph_up, Ph_down = np.asarray(yup(Ph, transform)), np.asarray(ydown(Ph, transform))
    Ne_up, Ne_down = np.asarray(yup(Ne, transform)), np.asarray(ydown(Ne, transform))
    Te_up, Te_down = np.asarray(yup(Te, transform)), np.asarray(ydown(Te, transform))

    # Forward boundary (dir=+1): "this"=f, "prev"=f_down (the opposite
    # direction); backward boundary (dir=-1): "prev"=f_up. See
    # sheath_boundary_parallel.py's module docstring for this convention.
    Ni_next_fwd, Pi_next_fwd, Vi_next_fwd = ion_boundary_values(
        +1.0, Nh, Nh_down, Th, Th_down, Ph, Ph_down, Vh, Ne, Ne_down, Te, Te_down, Z, AA,
    )
    Ni_next_bwd, Pi_next_bwd, Vi_next_bwd = ion_boundary_values(
        -1.0, Nh, Nh_up, Th, Th_up, Ph, Ph_up, Vh, Ne, Ne_up, Te, Te_up, Z, AA,
    )

    ddt_NV_mine = np.asarray(
        evolve_momentum(
            Nh, NVh, Ph, AA, geometry, transform,
            Nlim_up_bndry=Ni_next_fwd, Nlim_down_bndry=Ni_next_bwd,
            V_up_bndry=Vi_next_fwd, V_down_bndry=Vi_next_bwd,
            P_up_bndry=Pi_next_fwd, P_down_bndry=Pi_next_bwd,
        )
    )

    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    is_boundary = np.asarray(transform.forward.is_boundary) | np.asarray(transform.backward.is_boundary)

    diff = np.abs(ddt_NV_mine - ddt_NV_hermes3)[interior_x]
    boundary_here = is_boundary[interior_x]

    assert boundary_here.any(), "test grid has no boundary points to check -- picked the wrong grid"

    # Boundary points (the sheath formula itself) are genuine machine
    # precision (~5e-23). Non-boundary points retain a ~2.75e-8 floor --
    # investigated 2026-07-06 in response to a direct question about
    # component pass-ordering ("do you have access to the correct thing to
    # pass into your function?"). An initial instrumentation attempt wrongly
    # concluded hermes-3's real V.yup() is built from a pre-reconstruction
    # NV_solver that's 0.0 for h+ at the worst point -- that was a bug in
    # the debugging itself (unnamespaced outputVars() debug keys let the
    # electron species instance overwrite h+'s values in the shared Options
    # state tree). Fixing the instrumentation to be species-namespaced
    # showed h+'s own NV_solver and reconstructed NV agree exactly there,
    # disproving the claim. The real explanation: hermes-3's own dumped
    # V.yup() was identical to V at every point sampled along a y-column,
    # even on this straight/untwisted slab grid where the correct yup()
    # value is V shifted to y+1 (bsting_lite's own yup(V) correctly reproduces
    # that shift bit-for-bit at every point checked). So whatever
    # parallel-slice cache V.yup() reads at outputVars()-time has already
    # reverted to BOUT++'s Field3D trivial self-fallback -- it simply isn't
    # the value Div_par_fvv used inside finally(). Confirmed: not a formula
    # disagreement, but no access to the correct intermediate value from a
    # single dumped snapshot -- not further diagnosable this way. Also
    # confirmed NOT the config/normalization.py proton-mass bug (category
    # 5, unchanged before/after that fix) and NOT an
    # interpolation-commutativity bug (tried computing V_up as
    # NV_up/(AA*Nlim_up) matching ion_viscosity's category-8 fix -- zero
    # effect here, and it regressed a *different* curved-grid test
    # elsewhere, so reverted -- see evolve_momentum.py's own note). Not a
    # bsting_lite-fixable discrepancy. See PRECISION_AUDIT.md category 5 for
    # the full writeup.
    assert diff[boundary_here].max() < 1e-13, (
        f"max abs diff at boundary points {diff[boundary_here].max():.3e} (tolerance 1e-13)"
    )
    assert diff[~boundary_here].max() < 1e-6, (
        f"max abs diff at non-boundary points {diff[~boundary_here].max():.3e} (tolerance 1e-6) "
        "-- adding the *_bndry override machinery should not perturb interior points at all"
    )
