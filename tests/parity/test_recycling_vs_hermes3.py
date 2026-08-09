"""Tier-2/3 parity check: bsting_lite's target (parallel/y-boundary)
recycling (physics/recycling.py, wired into physics/rhs.py via
config.include_target_recycling) against a real, compiled hermes-3 run.

Scope: target-recycling only -- see physics/recycling.py's module
docstring for why (the real recycling_fci.cxx's sol/pfr/pump branches are
unimplemented dead code, and no real FCI/stellarator example uses this
component at all; the only real FCI-mode reference,
tests/integrated/1D-sheathtest-recycling-fci, uses target_recycle alone).

This run's config (tests/validation_runs/recycling_target_ny32/) extends
the existing sheath_boundary_parallel_ny32_v2 setup (same h+/e MMS-pinned
background) with a third, disable_ddt-pinned neutral species "h" that only
exists to receive recycling's density_source/energy_source contribution,
plus [recycling_fci]/target_recycle on h+ -- isolating recycling's own
Sh_target_recycle/Eh_target_recycle diagnostic channels from any other
component, matching this project's per-channel validation methodology
(see the atomic-reactions parity test for the same pattern).
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.config.schema import RunConfig, SolverConfig, SpeciesConfig
from bsting_lite.fci.transform import build_fci_transform, ydown, yup
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.physics.recycling import target_recycling_source
from bsting_lite.physics.rhs import build_rhs
from bsting_lite.physics.sheath_boundary_parallel import ion_boundary_values

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "recycling_target_ny32"
GRID_FILE = RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)

AA = 1.0  # h+ mass number
Z = 1.0  # h+ charge
DENSITY_FLOOR = 1e-5
RECYCLE_MULTIPLIER = 0.08
RECYCLE_ENERGY_EV = 3.0  # real C++ default (target_recycle_energy)


def test_target_recycling_channels_match_hermes3_diagnostics():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)

    Nh = get_field(DMP_FILE, "Nh+", t_index=0)
    Ph = get_field(DMP_FILE, "Ph+", t_index=0)
    Th = get_field(DMP_FILE, "Th+", t_index=0)
    NVh = get_field(DMP_FILE, "NVh+", t_index=0)
    Ne = get_field(DMP_FILE, "Ne", t_index=0)
    Te = get_field(DMP_FILE, "Te", t_index=0)
    S_hermes3 = get_field(DMP_FILE, "Sh_target_recycle", t_index=0)
    E_hermes3 = get_field(DMP_FILE, "Eh_target_recycle", t_index=0)

    Nlim = np.maximum(Nh, DENSITY_FLOOR)
    Vh = NVh / (AA * Nlim)

    Nh_up, Nh_down = np.asarray(yup(Nh, transform)), np.asarray(ydown(Nh, transform))
    Th_up, Th_down = np.asarray(yup(Th, transform)), np.asarray(ydown(Th, transform))
    Ph_up, Ph_down = np.asarray(yup(Ph, transform)), np.asarray(ydown(Ph, transform))
    Ne_up, Ne_down = np.asarray(yup(Ne, transform)), np.asarray(ydown(Ne, transform))
    Te_up, Te_down = np.asarray(yup(Te, transform)), np.asarray(ydown(Te, transform))

    # Same forward/backward convention as sheath_boundary_parallel's own
    # test -- recycling reads exactly the same sheath-consistent Ni_next/
    # Vi_next values evolve_momentum's *_bndry overrides use, since real
    # hermes-3's recycling_fci runs after sheath_boundary_parallel and
    # reads the same setBoundary()'d Field3D companions (confirmed from
    # sheath_boundary_parallel.cxx / recycling_fci.cxx source).
    Ni_next_fwd, _, Vi_next_fwd = ion_boundary_values(
        +1.0, Nh, Nh_down, Th, Th_down, Ph, Ph_down, Vh, Ne, Ne_down, Te, Te_down, Z, AA,
    )
    Ni_next_bwd, _, Vi_next_bwd = ion_boundary_values(
        -1.0, Nh, Nh_up, Th, Th_up, Ph, Ph_up, Vh, Ne, Ne_up, Te, Te_up, Z, AA,
    )

    density_source, energy_source = target_recycling_source(
        Nh, Vh, Ni_next_fwd, Vi_next_fwd, Ni_next_bwd, Vi_next_bwd,
        fv_geometry, RECYCLE_MULTIPLIER, RECYCLE_ENERGY_EV, NORMALIZATION.Tnorm,
    )
    density_source = np.asarray(density_source)
    energy_source = np.asarray(energy_source)

    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    is_boundary = np.asarray(transform.forward.is_boundary) | np.asarray(transform.backward.is_boundary)

    diff_S = np.abs(density_source - S_hermes3)[interior_x]
    diff_E = np.abs(energy_source - E_hermes3)[interior_x]
    boundary_here = is_boundary[interior_x]

    assert boundary_here.any(), "test grid has no boundary points to check -- picked the wrong grid"
    # Sanity check this isn't a degenerate zero-vs-zero pass (see the
    # atomic-reactions parity test's own methodology note about this
    # exact pitfall).
    assert np.abs(S_hermes3[interior_x][boundary_here]).max() > 1e-8
    assert np.abs(E_hermes3[interior_x][boundary_here]).max() > 1e-8

    assert diff_S.max() < 1e-13, f"max abs diff in density_source {diff_S.max():.3e} (tolerance 1e-13)"
    assert diff_E.max() < 1e-13, f"max abs diff in energy_source {diff_E.max():.3e} (tolerance 1e-13)"


def test_rhs_matches_hermes3_combined():
    """Full build_rhs pipeline (sheath_boundary_parallel + target
    recycling together), checked against real ddt(NVh+) -- confirms
    adding recycling on top of the already-exact sheath momentum equation
    doesn't disturb it. Deliberately does NOT compare ddt(Nh)/ddt(Ph):
    this run's BOUT.inp pins Nh/Ph via `disable_ddt = true`, and
    evolve_density.cxx/evolve_pressure.cxx explicitly force ddt(N)/ddt(P)
    to exactly 0.0 for a disable_ddt species (confirmed from source,
    *after* the real physics computation) -- so hermes-3's own dumped
    ddt(Nh)/ddt(Ph) is a solver-level override, not the real recycling-
    inclusive derivative bsting_lite (which has no disable_ddt concept)
    correctly returns. The per-channel test above already validates the
    recycling formula itself exactly; this test only checks it composes
    correctly with sheath_boundary_parallel in the same rhs() call.
    "h" has no momentum equation in this run's BOUT.inp (recycling_fci's
    target-recycle branch never reads species_to["velocity"]), so its
    momentum state is a zero placeholder, matching physics/state.py's
    "always real, if unevolved just pinned" convention."""
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)

    config = RunConfig(
        grid_file=Path("unused"), normalization=NORMALIZATION, solver=SolverConfig(),
        species_config=(
            SpeciesConfig(name="h+", charge=1.0, AA=1.0,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True,
                          recycle_multiplier=RECYCLE_MULTIPLIER, recycle_energy_eV=RECYCLE_ENERGY_EV),
            SpeciesConfig(name="e", charge=-1.0, AA=1.0 / 1836.0, is_electron=True,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True),
            SpeciesConfig(name="h", charge=0.0, AA=1.0,
                          evolve_density=True, evolve_pressure=True),
        ),
        include_sheath_boundary_parallel=True,
        include_target_recycling=True,
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)

    def _species_state(name, has_momentum):
        density = get_field(DMP_FILE, f"N{name}", t_index=0)
        return {
            "density": density,
            "momentum": get_field(DMP_FILE, f"NV{name}", t_index=0) if has_momentum else np.zeros_like(density),
            "pressure": get_field(DMP_FILE, f"P{name}", t_index=0),
        }

    state = {
        "species": {
            "h+": _species_state("h+", has_momentum=True),
            "e": _species_state("e", has_momentum=True),
            "h": _species_state("h", has_momentum=False),
        },
        "fields": {},
    }
    dstate = rhs(0.0, state, None)

    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)

    # Only h+.momentum -- see this test's docstring for why h+/e's own
    # density/pressure and h's density/pressure are not comparable here.
    field_key = {"density": "N", "momentum": "NV", "pressure": "P"}
    checks = [("h+", "momentum")]
    tol = 1e-11
    for name, field in checks:
        mine = np.asarray(dstate["species"][name][field])
        hermes3 = get_field(DMP_FILE, f"ddt({field_key[field]}{name})", t_index=0)
        diff = np.abs(mine - hermes3)[interior_x]
        assert diff.max() < tol, f"{name}.{field}: max abs diff {diff.max():.3e} (tolerance {tol})"
