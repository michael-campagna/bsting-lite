"""Tier-2/3 parity check: bsting_lite's evolve_pressure thermal_conduction term
(operators/finite_volume.py::div_par_k_grad_par_mod) against the real,
compiled hermes-3 binary, on hermes-3's own MMS conduction test case
(tests/integrated/1D-conduction-fci).

This config uses electrons with *no* evolve_momentum -- since
``species.isSet("velocity")`` is false, evolve_pressure.cxx's entire
advection/p_div_v block is skipped (already validated separately, together,
in test_evolve_pressure_vs_hermes3.py), isolating the conduction term alone.
``kappa_par`` is read directly from hermes-3's own ``kappa_par_e`` diagnostic
rather than recomputed from collision physics -- the ``collisions``
component (needed to get a collision frequency) isn't ported yet; this
config exercises the *real* hermes-3 ``collisions`` component to produce a
real kappa_par, this port just isn't required to reproduce it yet (see
evolve_pressure.py's module docstring).

Same "evaluate the MMS source formula directly in Python" pattern as the
other evolve_* parity tests -- hermes-3's own ``SPe`` diagnostic stays
exactly zero here for the same isMMS reason as evolve_pressure_vs_hermes3.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.physics.evolve_pressure import evolve_pressure

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "evolve_pressure_conduction_ny16"
GRID_FILE = RUN_DIR / "MMS_straight_slab_6_16_4.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)
AA_ELECTRON = 1.0 / 1836.0


def _mms_pe_source(ny: int) -> np.ndarray:
    """[Pe] source = ... from this run's BOUT.inp, evaluated at BOUT++'s
    cell-centre y location."""
    dy = 2 * np.pi / ny
    y = (np.arange(ny) + 0.5) * dy
    return (
        0.252529947526105 * np.sqrt(2) * (0.5 * np.sin(y) + 1) ** 1.5 * (2.0 * np.sin(y) + 4) * np.cos(y) ** 2
        / ((0.3 * np.sin(y) + 1) * (-0.5 * np.sqrt((0.5 * np.log(10.0 * np.sin(y) + 20) - 1) ** 2 + 4.0e-5)
                                     + 1.25 * np.log(10.0 * np.sin(y) + 20) - 0.5 * np.log(3.0e+17 * np.sin(y) + 1.0e+18) + 30.4))
        - 4.16001089238855e-58 * np.sqrt(2) * (0.3 * np.sin(y) + 1) * (0.5 * np.sin(y) + 1) ** 0.5 * (2.0 * np.sin(y) + 4) * np.cos(y) ** 2
        / ((1.97680042298754e-58 * np.sin(y) + 6.58933474329179e-58) * (-0.5 * np.sqrt((0.5 * np.log(10.0 * np.sin(y) + 20) - 1) ** 2 + 4.0e-5)
                                                                          + 1.25 * np.log(10.0 * np.sin(y) + 20) - 0.5 * np.log(3.0e+17 * np.sin(y) + 1.0e+18) + 30.4))
        - 6.00186243707951e-61 * np.sqrt(2) * (0.3 * np.sin(y) + 1) * (0.5 * np.sin(y) + 1) ** 1.5 * (2.0 * np.sin(y) + 4)
        * (1.5e+17 * np.cos(y) / (3.0e+17 * np.sin(y) + 1.0e+18) - 12.5 * np.cos(y) / (10.0 * np.sin(y) + 20)
           + 2.5 * (0.5 * np.log(10.0 * np.sin(y) + 20) - 1) * np.cos(y) / (np.sqrt((0.5 * np.log(10.0 * np.sin(y) + 20) - 1) ** 2 + 4.0e-5) * (10.0 * np.sin(y) + 20)))
        * np.cos(y) / ((1.97680042298754e-58 * np.sin(y) + 6.58933474329179e-58)
                       * (-0.0164473684210526 * np.sqrt((0.5 * np.log(10.0 * np.sin(y) + 20) - 1) ** 2 + 4.0e-5)
                          + 0.0411184210526316 * np.log(10.0 * np.sin(y) + 20) - 0.0164473684210526 * np.log(3.0e+17 * np.sin(y) + 1.0e+18) + 1) ** 2)
        + 5.5466811898514e-58 * np.sqrt(2) * (0.3 * np.sin(y) + 1) * (0.5 * np.sin(y) + 1) ** 1.5 * (2.0 * np.sin(y) + 4) * np.sin(y)
        / ((1.97680042298754e-58 * np.sin(y) + 6.58933474329179e-58) * (-0.5 * np.sqrt((0.5 * np.log(10.0 * np.sin(y) + 20) - 1) ** 2 + 4.0e-5)
                                                                          + 1.25 * np.log(10.0 * np.sin(y) + 20) - 0.5 * np.log(3.0e+17 * np.sin(y) + 1.0e+18) + 30.4))
        - 1.10933623797028e-57 * np.sqrt(2) * (0.3 * np.sin(y) + 1) * (0.5 * np.sin(y) + 1) ** 1.5 * np.cos(y) ** 2
        / ((1.97680042298754e-58 * np.sin(y) + 6.58933474329179e-58) * (-0.5 * np.sqrt((0.5 * np.log(10.0 * np.sin(y) + 20) - 1) ** 2 + 4.0e-5)
                                                                          + 1.25 * np.log(10.0 * np.sin(y) + 20) - 0.5 * np.log(3.0e+17 * np.sin(y) + 1.0e+18) + 30.4))
        - 1.66400435695542e-58 * np.sqrt(2) * (0.5 * np.sin(y) + 1) ** 1.5 * (2.0 * np.sin(y) + 4) * np.cos(y) ** 2
        / ((1.97680042298754e-58 * np.sin(y) + 6.58933474329179e-58) * (-0.5 * np.sqrt((0.5 * np.log(10.0 * np.sin(y) + 20) - 1) ** 2 + 4.0e-5)
                                                                          + 1.25 * np.log(10.0 * np.sin(y) + 20) - 0.5 * np.log(3.0e+17 * np.sin(y) + 1.0e+18) + 30.4))
    )


def test_evolve_pressure_conduction_matches_hermes3_first_rhs_evaluation():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)

    Ne = get_field(DMP_FILE, "Ne", t_index=0)
    Pe = get_field(DMP_FILE, "Pe", t_index=0)
    kappa_par = get_field(DMP_FILE, "kappa_par_e", t_index=0)
    ddt_Pe_hermes3 = get_field(DMP_FILE, "ddt(Pe)", t_index=0)

    source = _mms_pe_source(raw_grid.ny).reshape(1, raw_grid.ny, 1)
    source = np.broadcast_to(source, Ne.shape)

    V_zero = np.zeros_like(Ne)  # electrons have no evolve_momentum in this config
    ddt_P_mine = np.asarray(
        evolve_pressure(Ne, Pe, V_zero, AA_ELECTRON, geometry, transform, fv_geometry,
                         kappa_par=kappa_par, source=source)
    )

    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros_like(not_boundary)
    mask[interior_x] = not_boundary[interior_x]

    diff = np.abs(ddt_P_mine - ddt_Pe_hermes3)[mask]
    # Previously ~1.3e-8 (relative ~4e-7) -- root-caused to the same
    # proton-mass constant mismatch in config/normalization.py fixed
    # 2026-07-06 (PRECISION_AUDIT.md category 6, since folded into
    # category 5): rho_s0/Cs0/Omega_ci all derive from this constant, so
    # every SI<->normalized conversion in the geometry/conduction pipeline
    # carried the same ~1.5e-8 relative error. Now genuine machine
    # precision (~3e-16).
    assert diff.max() < 1e-13, f"max abs diff {diff.max():.3e} (tolerance 1e-13)"
