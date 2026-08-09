"""Tier-2/3 parity check: bsting_lite's fixed-fraction impurity radiated
power (physics/fixed_fraction_radiation.py, wired into physics/rhs.py via
config.fixed_fraction_radiation; the cell-averaging it depends on is
physics/cell_average.py -- task #124-#127, 2026-07-13) against a real,
compiled hermes-3 run on the curved fci-example-1 grid.

Per user decision 2026-07-13: this is the *fixed-fraction* impurity model
(no separate transport equation, no charge-state resolution) -- see
physics/fixed_fraction_radiation.py's own module docstring for why this
was chosen over the full multi-charge-state ADAS species tree.

Exercises three cooling curves at once (carbon/neon/hutchinson_carbon),
each an independent ``fixed_fraction_<curve>`` component instance -- real
hermes-3 lets you combine several impurities this way. Also includes a
``[c] type = fixed_fraction_ions`` species (physics/fixed_fraction_ions.py)
for completeness, though it has no dump field to compare against (it's a
trivial ``Ni = fraction*Ne`` overwrite with no ddt of its own -- validated
by inspection/formula, not a numerical comparison).

Two tiers, matching this project's established methodology:
1. ``test_curves_match_hermes3_diagnostics``: each curve's own radiated-
   power channel checked directly against hermes-3's own
   ``R<name>`` diagnostic (``R<name> = -radiation``, i.e. what gets
   subtracted from ``energy_source``).
2. ``test_rhs_matches_hermes3_combined``: the full build_rhs pipeline
   (all three curves active together) checked against real
   ddt(Ne)/ddt(NVe)/ddt(Pe).
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.config.schema import FixedFractionRadiationConfig, RunConfig, SolverConfig, SpeciesConfig
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.physics.boundary_x import XBoundaryCondition
from bsting_lite.physics.fixed_fraction_radiation import fixed_fraction_radiated_power
from bsting_lite.physics.rhs import build_rhs

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "fixed_fraction_radiation_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
NEUMANN_0 = (XBoundaryCondition("neumann", 0.0), XBoundaryCondition("neumann", 0.0))
CURVES = (
    ("carbon", "fixed_fraction_carbon", 0.02),
    ("neon", "fixed_fraction_neon", 0.01),
    ("hutchinson_carbon", "fixed_fraction_hutchinson_carbon", 0.02),
)


def _species_state(dmp_file, name):
    return {
        "density": get_field(dmp_file, f"N{name}", t_index=0),
        "momentum": get_field(dmp_file, f"NV{name}", t_index=0),
        "pressure": get_field(dmp_file, f"P{name}", t_index=0),
    }


def _skip_if_missing():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")


def test_curves_match_hermes3_diagnostics():
    _skip_if_missing()

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), NORMALIZATION)

    Ne = get_field(DMP_FILE, "Ne", t_index=0)
    Te = get_field(DMP_FILE, "Te", t_index=0)

    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    interior_y = slice(1, raw_grid.ny - 1)  # exclude y-wraparound artifacts, see cell_average.py's own docstring
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    mask[interior_x, interior_y] = True

    # Actual achieved max rel diff: carbon 2.10e-12, neon 2.19e-12,
    # hutchinson_carbon 8.11e-16 -- essentially machine precision (the
    # polynomial coefficients themselves are only given to ~9 significant
    # figures in the C++ source, so this is close to the best achievable).
    for curve, section, fraction in CURVES:
        mine = np.asarray(
            fixed_fraction_radiated_power(Ne, Te, geometry.J, curve, fraction, NORMALIZATION)
        )
        hermes3 = -get_field(DMP_FILE, f"R{section}", t_index=0)
        diff = np.abs(mine - hermes3)[mask]
        rel = diff / np.maximum(np.abs(hermes3)[mask], 1e-300)
        assert rel.max() < 1e-9, f"{curve}: max rel diff {rel.max():.3e} (rtol 1e-9)"


def test_rhs_matches_hermes3_combined():
    _skip_if_missing()

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)

    config = RunConfig(
        grid_file=Path("unused"), normalization=NORMALIZATION, solver=SolverConfig(),
        species_config=(
            SpeciesConfig(name="e", charge=-1.0, AA=1.0 / 1836.0, is_electron=True,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                          density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0),
        ),
        fixed_fraction_radiation=tuple(
            FixedFractionRadiationConfig(curve=curve, fraction=fraction, name=section)
            for curve, section, fraction in CURVES
        ),
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)
    state = {"species": {"e": _species_state(DMP_FILE, "e")}, "fields": {}}
    dstate = rhs(0.0, state, None)

    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    interior_y = slice(1, raw_grid.ny - 1)
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    mask[interior_x] = not_boundary[interior_x]
    mask[:, 0, :] = False
    mask[:, -1, :] = False

    field_key = {"density": "N", "momentum": "NV", "pressure": "P"}
    tol = 1e-11
    for field in ("density", "momentum", "pressure"):
        mine = np.asarray(dstate["species"]["e"][field])
        hermes3 = get_field(DMP_FILE, f"ddt({field_key[field]}e)", t_index=0)
        diff = np.abs(mine - hermes3)[mask]
        assert diff.max() < tol, f"e.{field}: max abs diff {diff.max():.3e} (tolerance {tol})"
