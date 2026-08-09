"""Tier-2/3 parity check: bsting_lite's AMJUEL/Amjuel atomic reaction
components (physics/amjuel_hyd_ionisation.py, physics/amjuel_hyd_
recombination.py, physics/hydrogen_charge_exchange.py, wired into
physics/rhs.py via config.include_{ionisation,recombination,
charge_exchange}) against a real, compiled hermes-3 run on the curved
fci-example-1 grid.

None of these components are used by any real FCI/stellarator example in
hermes-3 (confirmed by grepping every ``examples/{fci,stellarator}/*/
BOUT.inp``) -- ported anyway per the project's "include all the same
physics" scope. ``hydrogen_charge_exchange`` covers only the same-isotope
case (``h + h+ -> h+ + h``) -- this project has no deuterium/tritium
species for the cross-isotope case.

Per explicit user direction (2026-07-06): two tiers of checks, matching
how this was actually validated during development --

1. ``test_*_channels_match_hermes3_diagnostics``: each reaction's
   individual output channels checked SEPARATELY against hermes-3's own
   per-channel diagnostics (``S``/``F``/``E``/``R`` for ionisation and
   recombination; ``F``/``E``/``K`` for charge exchange) -- this isolates
   each reaction's own formula correctness from the others, and from the
   pre-existing evolve_density/momentum/pressure baseline precision floor
   already characterized on this grid (see e.g.
   ``rhs_combined_fci_example_1_curved``). A bug in one component, or in
   the shared evolve_* baseline, cannot masquerade as a bug in another.
2. ``test_rhs_matches_hermes3_combined``: the full ``build_rhs`` pipeline
   with all three components active together, checked against real
   ddt(N)/ddt(NV)/ddt(P) -- confirms the momentum/energy bookkeeping
   assembled on top of the four core channels (electron quasineutrality
   correction, kinetic-to-thermal terms, charge-exchange frictional
   heating) is also correct.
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
from bsting_lite.physics.amjuel_hyd_ionisation import amjuel_hyd_ionisation
from bsting_lite.physics.amjuel_hyd_recombination import amjuel_hyd_recombination
from bsting_lite.physics.boundary_x import XBoundaryCondition
from bsting_lite.physics.hydrogen_charge_exchange import (
    hydrogen_charge_exchange_same_isotope,
    hydrogen_charge_exchange_same_isotope_energy,
    hydrogen_cx_rate_coefficient,
)
from bsting_lite.physics.rhs import build_rhs

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "atomic_reactions_curved"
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


def _skip_if_missing():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")


def _assert_close(name, mine, hermes3, rtol=CHANNEL_RTOL):
    diff = np.abs(np.asarray(mine) - hermes3)
    scale = np.abs(hermes3).max()
    rel = diff.max() / scale if scale > 0 else diff.max()
    assert rel < rtol, f"{name}: max abs diff {diff.max():.3e}, scale {scale:.3e}, rel {rel:.3e} (tolerance {rtol})"


def test_ionisation_channels_match_hermes3_diagnostics():
    _skip_if_missing()
    Ne = get_field(DMP_FILE, "Ne", t_index=0)
    Te = get_field(DMP_FILE, "Te", t_index=0)
    Nh = get_field(DMP_FILE, "Nh", t_index=0)
    Th = get_field(DMP_FILE, "Th", t_index=0)
    Vh = get_field(DMP_FILE, "NVh", t_index=0) / np.maximum(Nh, 1e-5)

    S, F, E, R_loss = amjuel_hyd_ionisation(Ne, Te, Nh, Th, Vh, AA=1.0, normalization=NORMALIZATION)

    _assert_close("S", S, get_field(DMP_FILE, "Sh+_iz", t_index=0))
    _assert_close("F", F, get_field(DMP_FILE, "Fh+_iz", t_index=0))
    _assert_close("E", E, get_field(DMP_FILE, "Eh+_iz", t_index=0))
    _assert_close("R", -np.asarray(R_loss), get_field(DMP_FILE, "Rh+_ex", t_index=0))


def test_recombination_channels_match_hermes3_diagnostics():
    _skip_if_missing()
    Ne = get_field(DMP_FILE, "Ne", t_index=0)
    Te = get_field(DMP_FILE, "Te", t_index=0)
    Nhp = get_field(DMP_FILE, "Nh+", t_index=0)
    Thp = get_field(DMP_FILE, "Th+", t_index=0)
    Vhp = get_field(DMP_FILE, "NVh+", t_index=0) / np.maximum(Nhp, 1e-5)

    S, F, E, R_loss = amjuel_hyd_recombination(Ne, Te, Nhp, Thp, Vhp, AA=1.0, normalization=NORMALIZATION)

    # hermes-3 negates S/F/E (not R) for recombination -- see
    # physics/amjuel_hyd_recombination.py's module docstring.
    _assert_close("S", -np.asarray(S), get_field(DMP_FILE, "Sh+_rec", t_index=0))
    _assert_close("F", -np.asarray(F), get_field(DMP_FILE, "Fh+_rec", t_index=0))
    _assert_close("E", -np.asarray(E), get_field(DMP_FILE, "Eh+_rec", t_index=0))
    _assert_close("R", -np.asarray(R_loss), get_field(DMP_FILE, "Rh+_rec", t_index=0))


def test_charge_exchange_channels_match_hermes3_diagnostics():
    _skip_if_missing()
    Nh = get_field(DMP_FILE, "Nh", t_index=0)
    Th = get_field(DMP_FILE, "Th", t_index=0)
    Vh = get_field(DMP_FILE, "NVh", t_index=0) / np.maximum(Nh, 1e-5)
    Nhp = get_field(DMP_FILE, "Nh+", t_index=0)
    Thp = get_field(DMP_FILE, "Th+", t_index=0)
    Vhp = get_field(DMP_FILE, "NVh+", t_index=0) / np.maximum(Nhp, 1e-5)

    atom_mom, _ion_mom, atom_rate, _ion_rate = hydrogen_charge_exchange_same_isotope(
        Nh, Th, Vh, 1.0, Nhp, Thp, Vhp, 1.0, NORMALIZATION,
    )
    _assert_close("F", atom_mom, get_field(DMP_FILE, "Fhh+_cx", t_index=0))
    _assert_close("K", atom_rate, get_field(DMP_FILE, "Khh+_cx", t_index=0))

    # hermes-3's same-isotope "E" diagnostic is the thermal-transfer term
    # only (ion_energy - atom_energy), NOT including the frictional-heating
    # term physics/hydrogen_charge_exchange.py's own energy function adds
    # (real, but not separately diagnosed by hermes-3 here) -- isolate it
    # the same way to make an apples-to-apples comparison.
    sigmav = hydrogen_cx_rate_coefficient(Th, 1.0, Thp, 1.0, NORMALIZATION)
    R = Nh * Nhp * sigmav
    thermal_only = (3.0 / 2.0) * R * Thp - (3.0 / 2.0) * R * Th
    _assert_close("E", thermal_only, get_field(DMP_FILE, "Ehh+_cx", t_index=0))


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
            SpeciesConfig(name="e", charge=-1.0, AA=1.0 / 1836.0, is_electron=True,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                          density_bc=NEUMANN_0, momentum_bc=NEUMANN_0, pressure_bc=NEUMANN_0),
        ),
        include_ionisation=True,
        include_recombination=True,
        include_charge_exchange=True,
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)
    state = {
        "species": {
            "h": _species_state(DMP_FILE, "h"),
            "h+": _species_state(DMP_FILE, "h+"),
            "e": _species_state(DMP_FILE, "e"),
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
    for name in ("h", "h+", "e"):
        for field in ("density", "momentum", "pressure"):
            mine = np.asarray(dstate["species"][name][field])
            hermes3 = get_field(DMP_FILE, f"ddt({field_key[field]}{name})", t_index=0)
            diff = np.abs(mine - hermes3)[mask]
            assert diff.max() < tol, f"{name}.{field}: max abs diff {diff.max():.3e} (tolerance {tol})"
