"""Tier-2/3 parity check: bsting_rf's anomalous_diffusion_3d (specifically
its D-driven density_source term, via operators/perpendicular.py::
div_a_grad_perp_fv) against the real, compiled hermes-3 binary.

Uses hermes-3's own dagp_fv_* grid-file fields directly (with the volume/
rho_s0**2 fix -- see below) rather than bsting_rf's own metric-derived
factors or ``resolve_dagp_fv_factors`` (whose cross-check would, correctly,
raise here: bsting_rf's own fac_XX/fac_ZZ derivation is *known* not to
agree with Zoidberg's construction on this grid -- see
dagp_fv_factors_from_geometry's docstring). This test validates the
*operator* (xflux/zflux/accumulation/upwinding) using known-good inputs,
independent of that separate, still-open derivation question.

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

import jax.numpy as jnp

from bsting_rf.config.normalization import Normalization
from bsting_rf.grid.gridfile import load_dagp_fv_fields, load_raw_grid
from bsting_rf.io.hermes3_dump import get_field
from bsting_rf.physics.anomalous_diffusion_3d import anomalous_diffusion_3d

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "anomalous_diffusion_3d_ny16"
GRID_FILE = RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)


def test_anomalous_diffusion_3d_density_source_matches_hermes3():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    grid_dagp_fv = load_dagp_fv_fields(GRID_FILE)
    assert grid_dagp_fv is not None, "expected this grid to carry Zoidberg's dagp_fv_* fields"

    dagp_fv_factors = {k: jnp.asarray(v) for k, v in grid_dagp_fv.items()}
    dagp_fv_factors["volume"] = dagp_fv_factors["volume"] / NORMALIZATION.rho_s0**2

    N = get_field(DMP_FILE, "Nh+", t_index=0)
    D = get_field(DMP_FILE, "anomalous_D_h+", t_index=0)
    density_source_hermes3 = get_field(DMP_FILE, "Sh+_anom", t_index=0)

    density_source_mine, _, _ = anomalous_diffusion_3d(N, AA=1.0, dagp_fv_factors=dagp_fv_factors, D=D)
    density_source_mine = np.asarray(density_source_mine)

    mxg = raw_grid.mxg
    # doubly-safe interior: this operator has no FCI-boundary flagging, so
    # a point's own x-neighbours must also be real interior points (see
    # module docstring).
    doubly_safe_interior_x = slice(mxg + 1, raw_grid.nx - mxg - 1)

    diff = np.abs(density_source_mine - density_source_hermes3)[doubly_safe_interior_x]
    # Measured achieved precision here is ~2.7e-19 (machine epsilon) once
    # the volume/rho_s0**2 fix is applied.
    assert diff.max() < 1e-12, f"max abs diff {diff.max():.3e} (tolerance 1e-12)"
