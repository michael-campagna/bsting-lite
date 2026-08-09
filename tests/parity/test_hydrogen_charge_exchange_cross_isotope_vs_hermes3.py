"""Tier-2/3 parity check: bsting_lite's CROSS-isotope hydrogen charge
exchange (physics/hydrogen_charge_exchange.py::
hydrogen_charge_exchange_cross_isotope, wired into physics/rhs.py via
config.include_charge_exchange_cross_isotope) against a real, compiled
hermes-3 run on the curved fci-example-1 grid.

Unlike the already-validated same-isotope case (test_atomic_reactions_vs_
hermes3.py), this reaction (``h + d+ -> h+ + d``, ``register_cx_hd`` in
hydrogen_charge_exchange.hxx) transfers particle density between the two
isotopes' N in addition to momentum/energy -- needs a second real
ion/neutral species pair of a different isotope, which this project
doesn't otherwise have (a synthetic "d"/"d+" AA=2.0 pair is used here,
see tests/validation_runs/hydrogen_charge_exchange_cross_isotope_curved).

Two tiers, matching this project's established methodology for reactions
with multiple channels (see test_atomic_reactions_vs_hermes3.py's own
docstring and PARITY.md's "Testing methodology" note):

1. ``test_cross_isotope_channels_match_hermes3_diagnostics``: the six
   channels hermes-3 itself separately diagnoses when Isotope1 != Isotope2
   (S/F/E/K for the "forward" atom1/ion2 pair, plus F2/E2 for ion1) each
   checked directly -- see hydrogen_charge_exchange_cross_isotope's own
   docstring for the exact algebraic correspondence (Shd+_cx == atom1's
   density_source, Fhd+_cx == atom1's momentum_source exactly (no other
   contribution), etc. -- verified by hand from hydrogen_charge_
   exchange.hxx's outputVars()/transform() before writing this test).
2. ``test_rhs_matches_hermes3_combined``: the full build_rhs pipeline,
   checked against real ddt(N/NV/P) for all four species -- this also
   exercises atom2/ion2's frictional-heating contributions, which aren't
   separately diagnosed by hermes-3 in either case.

The reference BOUT.inp enables BOTH ``h + d+ -> h+ + d`` and its reverse
``d + h+ -> d+ + h`` -- two physically distinct, independent reactions in
real hermes-3. ``physics/rhs.py::_apply_charge_exchange_cross_isotope``
applies both automatically whenever ``include_charge_exchange_cross_
isotope=True`` (it visits every ORDERED pair of distinct-isotope species
groups, not just one direction) -- found the hard way (task #121): the
first version of this reference only enabled the forward reaction, and
the full-ddt() comparison failed with an ~8e-5 absolute discrepancy on
every species' density until the reverse reaction was added to match.
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.config.schema import RunConfig, SolverConfig, SpeciesConfig
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.physics.boundary_x import XBoundaryCondition
from bsting_lite.physics.hydrogen_charge_exchange import hydrogen_charge_exchange_cross_isotope
from bsting_lite.physics.rhs import build_rhs

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "hydrogen_charge_exchange_cross_isotope_curved"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
NEUMANN_0 = (XBoundaryCondition("neumann", 0.0), XBoundaryCondition("neumann", 0.0))
CHANNEL_RTOL = 1e-6


def _species_state(dmp_file, name):
    return {
        "density": get_field(dmp_file, f"N{name}", t_index=0),
        "momentum": get_field(dmp_file, f"NV{name}", t_index=0),
        "pressure": get_field(dmp_file, f"P{name}", t_index=0),
    }


def _velocity(dmp_file, name, AA):
    # bsting_lite's own convention (physics/rhs.py::_build_working_species):
    # NV is mass-weighted momentum density, V = NV / (AA * N) -- matters
    # here since d/d+ have AA=2.0, unlike every other existing parity test
    # in this project (all AA=1.0 species, where this division is a no-op).
    N = get_field(dmp_file, f"N{name}", t_index=0)
    NV = get_field(dmp_file, f"NV{name}", t_index=0)
    return NV / (AA * np.maximum(N, 1e-5))


def _skip_if_missing():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")


def _assert_close(name, mine, hermes3, rtol=CHANNEL_RTOL):
    mine = np.asarray(mine)
    diff = np.abs(mine - hermes3)
    scale = np.maximum(np.abs(hermes3), 1e-300)
    rel = diff / scale
    assert rel.max() < rtol, f"{name}: max rel diff {rel.max():.3e} (rtol {rtol})"


def test_cross_isotope_channels_match_hermes3_diagnostics():
    _skip_if_missing()
    Nh = get_field(DMP_FILE, "Nh", t_index=0)
    Th = get_field(DMP_FILE, "Th", t_index=0)
    Vh = _velocity(DMP_FILE, "h", 1.0)
    Ndp = get_field(DMP_FILE, "Nd+", t_index=0)
    Tdp = get_field(DMP_FILE, "Td+", t_index=0)
    Vdp = _velocity(DMP_FILE, "d+", 2.0)
    Vd = _velocity(DMP_FILE, "d", 2.0)
    Vhp = _velocity(DMP_FILE, "h+", 1.0)

    result = hydrogen_charge_exchange_cross_isotope(
        Nh, Th, Vh, 1.0,
        Ndp, Tdp, Vdp, 2.0,
        Vd, Vhp,
        NORMALIZATION,
    )
    atom1_ds, atom1_ms, atom1_es = result["atom1"]
    ion1_ds, ion1_ms, ion1_es = result["ion1"]

    _assert_close("Shd+_cx", atom1_ds, get_field(DMP_FILE, "Shd+_cx", t_index=0))
    _assert_close("Fhd+_cx", atom1_ms, get_field(DMP_FILE, "Fhd+_cx", t_index=0))
    _assert_close("Ehd+_cx", atom1_es, get_field(DMP_FILE, "Ehd+_cx", t_index=0))
    _assert_close("Khd+_cx", result["atom_rate"], get_field(DMP_FILE, "Khd+_cx", t_index=0))
    _assert_close("Fd+h_cx", ion1_ms, get_field(DMP_FILE, "Fd+h_cx", t_index=0))
    _assert_close("Ed+h_cx", ion1_es, get_field(DMP_FILE, "Ed+h_cx", t_index=0))


def test_rhs_matches_hermes3_combined():
    _skip_if_missing()

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)

    config = RunConfig(
        grid_file=Path("unused"), normalization=NORMALIZATION, solver=SolverConfig(),
        species_config=(
            SpeciesConfig(name="h", charge=0.0, AA=1.0,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                          density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0),
            SpeciesConfig(name="h+", charge=1.0, AA=1.0,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                          density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0),
            SpeciesConfig(name="d", charge=0.0, AA=2.0,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                          density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0),
            SpeciesConfig(name="d+", charge=1.0, AA=2.0,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                          density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0),
        ),
        include_charge_exchange_cross_isotope=True,
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)
    state = {
        "species": {
            "h": _species_state(DMP_FILE, "h"),
            "h+": _species_state(DMP_FILE, "h+"),
            "d": _species_state(DMP_FILE, "d"),
            "d+": _species_state(DMP_FILE, "d+"),
        },
        "fields": {},
    }
    dstate = rhs(0.0, state, None)

    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    mask[interior_x] = not_boundary[interior_x]

    field_key = {"density": "N", "momentum": "NV", "pressure": "P"}
    tol = 1e-11
    for name in ("h", "h+", "d", "d+"):
        for field in ("density", "momentum", "pressure"):
            mine = np.asarray(dstate["species"][name][field])
            hermes3 = get_field(DMP_FILE, f"ddt({field_key[field]}{name})", t_index=0)
            diff = np.abs(mine - hermes3)[mask]
            assert diff.max() < tol, f"{name}.{field}: max abs diff {diff.max():.3e} (tolerance {tol})"
