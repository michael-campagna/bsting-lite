"""Tier-2/3 parity check: bsting_lite's anomalous_diffusion_3d (specifically
its D-driven density_source term, via operators/perpendicular.py::
div_a_grad_perp_fv) against the real, compiled hermes-3 binary.

Uses ``resolve_dagp_fv_factors``, which trusts this grid's own dagp_fv_*
fields directly (the same way ``Bxy`` is already trusted from the file --
see dagp_fv_factors_from_geometry's docstring for why bsting_lite doesn't try
to re-derive these from the metric tensor: Zoidberg's own construction is a
genuinely different, spline-based algorithm, confirmed on both this grid
and a real curved stellarator grid not to be a simple normalization
mismatch).

Two real findings from getting this to pass, both documented in
operators/perpendicular.py rather than silently fixed:

1. FieldFactory's "x" in a species' initial ``function``/``solution``
   apparently only evaluates correctly for pure-x-in-isolation expressions
   on this mesh type -- a `sin(a*x)*sin(b*z)`-style product evaluated to
   exactly 0 everywhere (confirmed: plain "x" alone gives the expected
   0.125/0.375/.../0.875 normalized fractions; option-parsed fields like
   ``anomalous_D`` vary correctly with both x and z). Root cause not fully
   diagnosed; worked around by using an x-only density profile here, which
   still fully exercises the X-flux term since g13=0 on this grid anyway
   (so the Z-flux and X-Z cross terms are identically zero regardless).
2. hermes-3's own ``dagp_fv_volume`` (read from the grid file) needs
   dividing by ``rho_s0**2`` before use -- confirmed from source
   (``FCI::getDagp_fv``'s ``*dagp *= rho_s0``, which only scales
   ``volume``) and empirically (this port's result disagreed with hermes-3
   by a suspiciously exact constant ratio that turned out to be
   ``1/rho_s0**2``).

Also: this operator reads x-neighbors directly with no FCI-boundary
flagging (unlike every y-direction operator in this project), so a point
merely being in ``interior_x`` isn't enough -- its immediate x-neighbours
must be real interior points too, or the comparison picks up guard-cell
contamination. See ``doubly_safe_interior_x`` below.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.grid.geometry import build_geometry
from bsting_lite.grid.gridfile import load_dagp_fv_fields, load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.perpendicular import resolve_dagp_fv_factors
from bsting_lite.physics.anomalous_diffusion_3d import anomalous_diffusion_3d

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "anomalous_diffusion_3d_ny16"
GRID_FILE = RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)


def test_anomalous_diffusion_3d_density_source_matches_hermes3():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = build_geometry(raw_grid, toroidal_y=False)
    grid_dagp_fv = load_dagp_fv_fields(GRID_FILE)
    assert grid_dagp_fv is not None, "expected this grid to carry Zoidberg's dagp_fv_* fields"

    dagp_fv_factors = resolve_dagp_fv_factors(geometry, NORMALIZATION, grid_dagp_fv=grid_dagp_fv)

    N = get_field(DMP_FILE, "Nh+", t_index=0)
    D = get_field(DMP_FILE, "anomalous_D_h+", t_index=0)
    density_source_hermes3 = get_field(DMP_FILE, "Sh+_anom", t_index=0)

    mxg = raw_grid.mxg
    density_source_mine, _, _ = anomalous_diffusion_3d(
        N, AA=1.0, dagp_fv_factors=dagp_fv_factors, mxg=mxg, D=D,
    )
    density_source_mine = np.asarray(density_source_mine)

    # doubly-safe interior: this operator has no FCI-boundary flagging, so
    # a point's own x-neighbours must also be real interior points (see
    # module docstring).
    doubly_safe_interior_x = slice(mxg + 1, raw_grid.nx - mxg - 1)

    diff = np.abs(density_source_mine - density_source_hermes3)[doubly_safe_interior_x]
    # Measured achieved precision here is ~2.7e-19 (machine epsilon) once
    # the volume/rho_s0**2 fix is applied.
    assert diff.max() < 1e-12, f"max abs diff {diff.max():.3e} (tolerance 1e-12)"
